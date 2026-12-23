# Standing vs Walking

A deep learning model that tells whether a person is **standing** or **walking**, trained on 96 images per class and running on video. In the video, every person gets a box, a label and a confidence.

**Watch first:** `demo/demo_video.mp4` (53 seconds, six clips the model never saw in training). The first five are picked because they show the behaviour clearly. The last one is a harder clip with mistakes in it.

## Results

| Test | Accuracy | Notes |
|---|---|---|
| Images, 5-fold cross-validation | **86.5%** | 166 of 192 correct, F1 0.86, ROC AUC 0.94 |
| Video, 18 held-out clips | **89.8%** | 4,265 labelled boxes; standing recall 86.1%, walking recall 90.9% |

Accuracy per fold ranges from 74% to 100%. That is a wide spread, and it is what you get with about 38 validation images per fold, so I would trust the average and not any single fold.

![Training curves](results/curves_dinov2_ft.png)
![Confusion matrix](results/confusion_dinov2_ft.png)

## How it works

```
video frame -> YOLO26 pose (find + track people) -> crop each person -> DINOv2 classifier -> p(walking)
                          |                                                                     |
                          +--> ankle positions --------> short time window (0.75 s) <-----------+
                                                                  |
                                                         standing / walking
```

1. **Classifier.** DINOv2 ViT-S/14, pretrained. The last 4 blocks and a new 2-class head are trained, the rest stays frozen. With under 200 images, training from scratch would just memorise them.
2. **Detection and tracking.** YOLO26s-pose finds people, keeps an ID on each one and gives ankle keypoints.
3. **Time window.** This part matters most on video, see below.

### Why single frames are not enough

When someone walks, their legs pass each other on every step. In that moment they look exactly like a person standing still. The usual fix is to average the last second of predictions, but that did not help: the "standing-looking" frames pull the average down.

So the window asks two different questions:

- **Was there a clear stride recently?** The 80th percentile of p(walking), not the mean.
- **Are the feet moving?** How much the gap between the ankles opens and closes, measured in body heights so distance from the camera does not matter.

A small logistic regression combines the two. Effect on the 18 held-out clips:

| Method | Accuracy | Balanced accuracy |
|---|---|---|
| Single frame | 79.6% | 82.0% |
| 1-second average | 79.2% | 81.2% |
| Stride cue only | 85.1% | 84.0% |
| **Stride + ankle movement (used)** | **89.8%** | **88.5%** |

### Model comparison (5-fold)

| Model | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| ConvNeXt-Tiny, fully fine-tuned | 84.4% | 0.842 | 0.909 |
| DINOv2, frozen + linear head | 85.4% | 0.854 | 0.904 |
| **DINOv2, last 4 blocks fine-tuned** | **86.5%** | **0.864** | 0.943 |
| ConvNeXt + fine-tuned DINOv2 | 85.9% | 0.859 | 0.945 |

They are close. The fine-tuned DINOv2 had the best F1, and it is one model instead of two.

## Dataset

Images are person crops from [JAAD](https://github.com/ykotseruba/JAAD), a public set of street videos where pedestrians are already labelled standing or walking.

- **96 standing and 96 walking** crops. The walking ones are 96 different people. The standing ones are 86 people, 10 of them used at two different moments.
- Crops were checked visually. Very dark ones, hidden legs, overlapping people, running and wrong labels (one "walking" person was riding a bike) were removed. Hard poses were kept.
- Standing people tend to be further from the camera in JAAD. Walking people were picked to match them in size, so the model cannot use image sharpness as a shortcut.
- `data/labels.csv` lists the source video, person and frame of every image.

**Keeping the test fair**

- Neighbouring JAAD clips can show the same street. They always go in the same fold.
- The video part uses separate clips: 10 to fit the time window, 18 for the final score. None of them is a training clip or next to one. The list is in `data/video_splits.json`.
- The time window was fitted using JAAD's labels on those 10 clips. That is extra labelled data beyond the 192 images, but the image classifier never sees it.

An earlier version that averaged frames scored only 57% on six clips. Those clips led to the current design, so they were moved to the tuning set and a new test set was chosen.

## Run it

**Quickest way:** open `notebooks/try_your_video.ipynb` in Google Colab, run all, and pick this zip and any video. Nothing to install.

**On your own machine:** Python 3.10+, and a GPU is recommended. Run these from inside the project folder.

```bash
pip install -r requirements.txt

# video file
python src/infer_video.py --source input.mp4 --out output.mp4

# webcam
python src/infer_video.py --source 0 --show
```

The YOLO weights download on first use. The trained classifier is included in `results/model.pt`.

To retrain: `python src/train.py`. To repeat the video test, get the JAAD clips and run:

```bash
python src/evaluate_video.py --clips JAAD_clips --annotations JAAD/annotations
```

`notebooks/train_colab.ipynb` does all of this on a free Colab GPU.

## Limitations

- **Unusual standing poses.** Leaning, shifting weight or a wide stance can look like a step.
- **People walking straight towards the camera.** Their ankles hardly separate, so there is less to go on.
- **Dark or backlit scenes.** The weakest test clips (67 to 71%) include a low sun straight into the lens and a dim snowy street.
- **Small people.** Anyone under 120 px tall is ignored.
- **One kind of footage.** Training and testing both use dashcam street video. Indoor or CCTV footage has not been tested.
- Someone who starts or stops walking gets the new label slightly late because of the time window.

With more time, I would add indoor footage and try a small temporal model on the keypoint sequence in place of the hand-made ankle cue.

## Files

```
src/train.py            cross-validation, model comparison, final training
src/infer_video.py      video and webcam inference
src/temporal.py         the time window
src/evaluate_video.py   fits the time window, scores the held-out clips
src/common.py           models and preprocessing
data/                   images, labels, video splits
results/                trained model, metrics, plots, per-frame logs
notebooks/              try your own video, candidate extraction, Colab training
demo/demo_video.mp4     result video
```

## Credits

- JAAD: Rasouli, Kotseruba and Tsotsos, "Are They Going to Cross? A Benchmark Dataset and Baseline for Pedestrian Crosswalk Behavior", ICCV Workshops 2017. Its licence is in `data/JAAD_LICENSE`.
- DINOv2 (Meta AI) through `timm`, YOLO26 by Ultralytics (AGPL-3.0, worth knowing before commercial use).
