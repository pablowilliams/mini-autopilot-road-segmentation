# Mini "autopilot" perception: road segmentation on comma10k

**Dashboard:** https://pablowilliams.github.io/mini-autopilot-road-segmentation/

Gives every pixel of a dashcam frame one of five classes, the way a driving
stack's perception layer does: road, lane marking, undrivable, movable (cars,
people) and my car (the bonnet). A U-Net written from scratch, scored with IoU.

```bash
python prepare_data.py                    # 1,000 random comma10k frames, shrunk to 192×144
python segment.py train                   # 30 epochs, ~13 min on an M2
python segment.py predict frame1.jpg ...  # paint your own dashcam frames
```

## The harness

IoU per class = overlap ÷ union of predicted and labelled pixels, from one
confusion matrix over the 150 test frames. Pixel accuracy alone flatters a model
here: undrivable and bonnet cover over three-quarters of each frame. The
baseline is a fixed "average road": the most common class at each pixel position
across the training frames, painted onto every test frame.

## Result (850 training frames, 150 test frames)

| Class | Baseline IoU | U-Net IoU |
|---|---|---|
| Road | 0.664 | 0.867 |
| Lane marking | 0.000 | 0.495 |
| Undrivable | 0.883 | 0.942 |
| Movable | 0.000 | 0.509 |
| My car | 0.868 | 0.969 |
| **Mean IoU** | **0.483** | **0.757** |
| Pixel accuracy | 89.2% | 95.8% |

The baseline gets the layout for free (sky up, bonnet down), so the real test
is the two classes that move: lane markings and other vehicles, where it scores
zero and the U-Net reaches about 0.5. Lane markings are a few pixels wide at
this resolution, so one pixel off costs a lot of IoU.

`test_examples.png`: four test frames; columns are frame, human labels, model.
The worst of the four is a rainy night street, where reflections are read as
vehicles and much of the wet road is missed.

## A bug worth knowing about

The first training run scored mIoU 0.103: every pixel was called "undrivable"
and the loss barely moved. The images had been permuted from height×width×
channel to channel-first without being copied, and on the Apple GPU (MPS) that
non-contiguous tensor trained to nothing, with no error. Overfitting 16 frames
showed it: loss 1.26 after 60 steps with the permuted tensor, 0.15 with the same
data made contiguous. `to_tensor` now calls `.contiguous()`.

## Scope

- 1,000 of comma10k's 10,000 frames, at 192×144 (the originals are 1164×874).
- `predict` works on still frames. Running it on a video needs the frames
  extracted first (for example `ffmpeg -i drive.mp4 -vf fps=5 f%04d.png`),
  since this project avoids a video library.
- A perception prototype. It does not steer anything.

## Requirements

Python 3.12, torch 2.x, numpy, Pillow. Apple GPU (MPS) when present, CPU otherwise.
