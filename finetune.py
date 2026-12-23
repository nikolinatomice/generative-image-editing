"""Fine-tune a conditional diffusion model for image editing.

    python finetune.py --task colorize --init-from ../diffusion/runs/<name>/checkpoint.pt --device cuda
"""
import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image
from tqdm import tqdm

import original  # noqa: F401  (must come before the next two imports)
from model import DiffusionUNet
from train import EMA, make_vis_grid

from edit_data import get_datasets
from edit_diffusion import EditDiffusion
from tasks import TASKS, make_condition

# Settings stored in the checkpoint that must not change when resuming.
FIXED = ("task", "image_size", "base_channels", "time_dim", "T", "data_dir", "seed")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default="colorize")
    p.add_argument("--data-dir", help="photo or paired folder; omit for CIFAR-10")
    p.add_argument("--image-size", type=int, default=32, help="multiple of 8")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--init-from", help="pretrained checkpoint: weights only")
    start.add_argument("--resume", help="continue an interrupted fine-tune")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--base-channels", type=int, default=64, help="ignored with --init-from")
    p.add_argument("--time-dim", type=int, default=256, help="ignored with --init-from")
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=50, help="total, including resumed epochs")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--sample-every", type=int, default=5, help="epochs between previews")
    p.add_argument("--sample-steps", type=int, default=50)
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = all (debug aid)")
    p.add_argument("--run-name")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_model(base_channels, time_dim):
    # input = noisy image (3) + condition image (3) + mask (1)
    return DiffusionUNet(in_channels=7, out_channels=3,
                         base_channels=base_channels, time_dim=time_dim)


def load_pretrained(model, ckpt):
    """Load 3-channel DDPM weights; the new input channels start at zero."""
    state = dict(ckpt["ema"])
    old = state["in_conv.weight"]
    if old.shape[1] != 3:
        raise ValueError("--init-from expects a 3-channel unconditional checkpoint")
    new = torch.zeros_like(model.in_conv.weight)
    new[:, :3] = old
    state["in_conv.weight"] = new
    model.load_state_dict(state)


@torch.no_grad()
def preview(model, diffusion, task, source, target, steps, seed):
    """Fixed validation images. Returns (grid of input | output | target, PSNR)."""
    g = torch.Generator(device=source.device).manual_seed(seed)
    cond = make_condition(task, source, generator=g)
    out = diffusion.sample(model, cond, steps=steps, generator=g)
    shown = cond[:, :3]
    if task == "inpaint":
        shown = shown * (1 - cond[:, 3:])  # masked area appears mid-gray
    rows = torch.stack([shown, out, target], 1).flatten(0, 1)
    mse = ((out - target) / 2).pow(2).mean((1, 2, 3))
    psnr = (-10 * torch.log10(mse.clamp(min=1e-10))).mean().item()
    scale = max(1, 128 // source.shape[-1])
    return make_vis_grid(rows, nrow=3, scale=scale), psnr


def main():
    args = parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        for key in FIXED:
            setattr(args, key, ckpt["args"][key])
    pretrained = None
    if args.init_from:
        pretrained = torch.load(args.init_from, map_location="cpu")
        saved = pretrained.get("args", {})
        for key in ("base_channels", "time_dim", "T"):
            setattr(args, key, saved.get(key, getattr(args, key)))
    elif not args.resume:
        print("No --init-from: training from scratch.")
    if args.image_size % 8:
        raise ValueError("--image-size must be a multiple of 8")

    train_set, val_set = get_datasets(args.task, args.data_dir, args.image_size, seed=args.seed)
    loader = DataLoader(train_set, batch_size=min(args.batch_size, len(train_set)),
                        shuffle=True, drop_last=True, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)
    val = [val_set[i] for i in range(min(8, len(val_set)))]
    val_source, val_target = (torch.stack(z).to(device) for z in zip(*val))

    model = build_model(args.base_channels, args.time_dim)
    if pretrained is not None:
        load_pretrained(model, pretrained)
    elif ckpt is not None:
        model.load_state_dict(ckpt["model"])
    model.to(device)
    ema = EMA(model, args.ema_decay)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / args.warmup_steps))
    start_epoch, step, best = 0, 0, float("-inf")
    if ckpt is not None:
        ema.shadow.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, best = ckpt["epoch"], ckpt["step"], ckpt["best"]
    if start_epoch >= args.epochs:
        raise SystemExit(f"Already at epoch {start_epoch}; raise --epochs.")

    diffusion = EditDiffusion(T=args.T, device=device)
    run_dir = (Path(args.resume).parent if args.resume else
               Path("runs") / (args.run_name or f"{args.task}-{time.strftime('%Y%m%d-%H%M%S')}"))
    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    print(f"Training {args.task} on {device}: {len(train_set)} images -> {run_dir}")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for i, (source, target) in enumerate(tqdm(loader, desc=f"epoch {epoch}", leave=False)):
            if args.max_steps_per_epoch and i >= args.max_steps_per_epoch:
                break
            source, target = source.to(device), target.to(device)
            cond = make_condition(args.task, source)
            t = torch.randint(0, args.T, (len(target),), device=device)
            noisy, noise = diffusion.add_noise(target, t)
            loss = F.mse_loss(model(torch.cat([noisy, cond], 1), t), noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model, step)
            step += 1
            total += loss.item()
            count += 1

        writer.add_scalar("train/loss", total / count, epoch)
        message = f"epoch {epoch}/{args.epochs}  loss {total / count:.4f}"

        is_best = False
        if epoch == start_epoch + 1 or epoch % args.sample_every == 0 or epoch == args.epochs:
            grid, psnr = preview(ema.shadow, diffusion, args.task, val_source, val_target,
                                 args.sample_steps, args.seed)
            writer.add_image("val/input_output_target", grid, epoch)
            writer.add_scalar("val/psnr", psnr, epoch)
            save_image(grid, run_dir / "samples" / f"epoch_{epoch:04d}.png")
            message += f"  val PSNR {psnr:.2f} dB"
            is_best, best = psnr > best, max(best, psnr)

        state = {"model": model.state_dict(), "ema": ema.shadow.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "epoch": epoch, "step": step, "best": best, "args": vars(args)}
        torch.save(state, run_dir / "checkpoint.tmp")
        os.replace(run_dir / "checkpoint.tmp", run_dir / "checkpoint.pt")
        if is_best:
            torch.save({"ema": state["ema"], "args": state["args"]}, run_dir / "best.pt")
        print(message)
        writer.flush()
    writer.close()


if __name__ == "__main__":
    main()
