# diffusion-edit

Image-to-image fine-tuning of the tiny DDPM from
[nikolinatomice/diffusion](https://github.com/nikolinatomice/diffusion).
The U-Net gets the input photo and a mask as extra channels.

## Setup

This repo imports the model, noise schedule and EMA from your local copy of
`diffusion`. It looks for that folder next to this one. If it is elsewhere:

```bash
export DIFFUSION_REPO=/path/to/diffusion
```

```bash
pip install -r requirements.txt
```

## Train

```bash
# colorization on CIFAR-10, starting from your unconditional checkpoint
python finetune.py --task colorize --init-from ../diffusion/runs/<name>/checkpoint.pt

# other tasks: inpaint, denoise, deblur
python finetune.py --task inpaint --init-from <checkpoint.pt>

# your own photos
python finetune.py --task colorize --data-dir photos/ --image-size 64 --batch-size 32 --init-from <checkpoint.pt>

# your own before/after edits (matching file names, aligned images)
#   pairs/input/001.jpg   pairs/target/001.jpg
python finetune.py --task paired --data-dir pairs/ --image-size 64 --batch-size 32 --init-from <checkpoint.pt>

tensorboard --logdir runs
python finetune.py --resume runs/<name>/checkpoint.pt --epochs 100
```

A CUDA GPU is used automatically if present. Previews (input, output, target) are
saved in `runs/<name>/samples/`. `best.pt` has the best preview PSNR so far.

## Edit a photo

```bash
python edit.py runs/<name>/best.pt photo.jpg -o out.png
python edit.py runs/<name>/best.pt photo.jpg --mask mask.png   # inpaint: white = fill
python edit.py runs/<name>/best.pt clean.jpg --corrupt         # try it on a clean photo
```

## Limits

- Output is a square center crop at the training size (32 px by default).
- Weights pretrained on CIFAR-10 carry over poorly to detailed, larger photos.
- There are no text instructions. One checkpoint does one edit.
- PSNR favors blurry, averaged results, so also look at the previews, especially
  for colorization and inpainting.
- The preview set is 8 images and also picks `best.pt`, so it is not a clean test set.
