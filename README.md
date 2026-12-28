# Pickleball Ball Tracking with WASB FAST_STEM

Track pickleballs in video with a faster version of **WASB (Widely Applicable Strong Baseline)**. FAST_STEM changes two settings of WASB's HRNet so that the network runs at half the resolution, which makes each model call about 4 times cheaper. A crop mode then runs the network only on a small region around the ball, which cuts the cost again.

This folder is a complete copy of the project's workflow for the FAST_STEM model. The main project in the [repository root](../README.md) keeps the original fine-tuned model. The three models are related like this:

| Model | Weights | Trained from |
| --- | --- | --- |
| WASB tennis | `../weights/wasb_tennis_best.pth.tar` | the WASB authors' release |
| Fine-tuned pickleball | `../weights/wasb_pickleball.pth.zip` | WASB tennis |
| **FAST_STEM pickleball** | `weights/wasb_fast_stem.pth.zip` | fine-tuned pickleball, then trained again with the FAST_STEM architecture |

<!-- All commands below are run from this folder:

```bash
cd FastStem
``` -->

## Project workflow

1. Extract frames from pickleball videos.
2. Annotate the ball position in each frame.
3. Convert the normalized labels into original-frame pixel coordinates.
4. Fine-tune with the FAST_STEM architecture.
5. Run inference, in crop or full-frame mode, to generate ball-position predictions and annotated videos.
6. Measure performance against the labels.
7. Draw the ball trajectory on the video.

Steps 1 to 3 and 6 to 7 use the same scripts as the main project. Steps 4 and 5 are specific to FAST_STEM.

## Training notebook

[Step4-Model_Training/wasb_fast_stem_train.ipynb](Step4-Model_Training/wasb_fast_stem_train.ipynb) runs on Kaggle with a GPU. It is the main project's training notebook with a `FAST_STEM` switch, exact target centres and hard-example mining added. See the [Step 4 README](Step4-Model_Training/README.md). You can open the training notebook directly on Kaggle: [fast-stem-wsab](https://www.kaggle.com/code/kevithmannage/fast-stem-wsab).

## Model architecture

FAST_STEM makes two changes to the HRNet config. The model code is the same as WASB's.

| | Original WASB | FAST_STEM |
| --- | --- | --- |
| Stem strides | `[1, 1]`: every stage at 288×512 | `[2, 1]`: every stage at 144×256 |
| Upsample before the head | none | one 4×4 stride-2 transposed conv + BN + ReLU (4,128 parameters) |
| Heatmaps | 3 × 288×512 | 3 × 288×512 (unchanged) |
| Parameters | 1,481,427 | 1,485,555 |
| Compute per model call (3 frames) | 28.15 GMACs | 7.19 GMACs |

The heatmap size, the decoding and the coordinates do not change, so the prediction CSVs have the same format as the main project's.

In the diagrams, each block is a tensor: its height shows the spatial resolution and its thickness shows the number of channels. A label such as `64 kernels 3×3×9` on an arrow means a convolution with 64 output channels whose kernels are 3×3 over 9 input channels. `s2` marks stride 2. Every convolution is followed by BatchNorm, and the counts marked `p` are trainable parameters. The counts were checked against `weights/wasb_fast_stem.pth.zip`.

### The whole network

The first convolution has stride 2, so branch B0 works at 144×256 instead of 288×512, and B1 to B3 are halved too. The upsample layer brings B0 back to 288×512 before the 1×1 head.

![FAST_STEM overview](assets/architecture/overview.svg)

### Stem and Stage 1

![Stem and Stage 1](assets/architecture/stem_stage1.svg)

### Stage 2

The stages have the same layers and weight shapes as in the original model; only the resolution of each branch is halved.

![Stage 2](assets/architecture/stage2.svg)

### Stage 3

![Stage 3](assets/architecture/stage3.svg)

### Stage 4

![Stage 4](assets/architecture/stage4.svg)

### Residual blocks

![BasicBlock and Bottleneck](assets/architecture/blocks.svg)

### Upsample, head and decoding

![Upsample, head and decoding](assets/architecture/head_decode.svg)

## Prepare training data

### 1. Install dependencies

```bash
pip install -r reqirement.txt
```

### 2. Add a video

Place a video in `vidoes/`. The commands below use `1.mp4` as an example; replace it with your video filename.

### 3. Extract video frames

```bash
python Step1-Frames/video_to_frames.py vidoes/1.mp4 frames/1_frames
```

This creates one PNG image per video frame in `frames/1_frames/`.

### 4. Label the ball

```bash
python Step2-Labelling/labelling_tool.py --label_video_path vidoes/1.mp4
```

The tool saves labels to `csv/1.csv`. Use the controls in the tool to mark ball positions, press `s` to save, and `e` to exit.

To correct the model's predictions instead of labelling from scratch, convert a prediction CSV into the tool's format and load it:

```bash
python convert_pred_to_label_csv.py vidoes/1.mp4 predictions/1/crop/1_pred.csv csv/1.csv
python Step2-Labelling/labelling_tool.py --label_video_path vidoes/1.mp4 --csv_path csv/1.csv
```

### 5. Convert labels to pixel coordinates

```bash
python Step3-FixLabels/fix_labels.py csv/1.csv 1_fixed.csv --frames_dir frames/1_frames
```

The converted labels are saved to `fixed_csv/1_fixed.csv`. Use them in the training notebook (Step 4) and to score predictions (Step 6).

## Run inference

### Model weights

The FAST_STEM pickleball weights are in `weights/wasb_fast_stem.pth.zip` (6.1 MB). `infer_video.py` reads the architecture from the checkpoint, so the main project's weights also work with `--weights ../weights/wasb_pickleball.pth.zip`.

### Run on a video

```bash
# crop mode (default)
python infer_video.py vidoes/1.mp4

# full frame for every group of 3 frames
python infer_video.py vidoes/1.mp4 --mode full

# both in one pass, with the agreement and speed-up between them
python infer_video.py vidoes/1.mp4 --compare
```

Results go to `predictions/1/crop/` (or `full/`):

| File | Content |
| --- | --- |
| `1_pred.csv` | `Frame, Visibility, X, Y, Score, Source` in original-frame pixels. `Source` is `crop`, `full` or `fallback` |
| `1_annotated.mp4` | Ball circle (blue: crop, white: full frame, orange: fallback), trail, crop box and a label per frame |
| `run_summary.json` | Settings, how the groups were processed, model time per frame and, with `--compare`, the agreement |

Use `python infer_video.py --help` to see all options. To re-draw the annotated video from a CSV without running the model, use `python annotate_from_csv.py vidoes/1.mp4 predictions/1/crop/1_pred.csv predictions/1/crop`.

### Crop (ROI) inference

Frames are processed in groups of 3, as in training. A small tracker (a straight-line fit for x and a parabola for y) predicts where the ball will be in the next 3 frames. When all 3 predicted positions fit in one 192×128 crop with a 24-pixel margin, the model runs on that crop only. The crop result is shifted back by the crop's offset and then mapped to video pixels with the usual inverse affine transform.

The full frame is used instead:

- at the start, and whenever the ball is lost;
- when the ball moves too far in 3 frames to fit in one crop;
- when the tracked blob stops moving (`--static-px`). A blob that stays still is not a ball in play, and without this check a fixed false detection can hold the crop for many frames (see [Results](#results-on-3_4));
- every 15 groups, as a safety check (`--full-every`).

If the crop finds no ball, or a ball touches an inner edge of the crop, the same group is run again on the full frame (fallback).

![Crop pipeline](assets/architecture/crop_pipeline.svg)

| Option | Default | Meaning |
| --- | --- | --- |
| `--crop-w`, `--crop-h` | 192, 128 | Crop size in 512×288 space (multiples of 8) |
| `--margin` | 24 | Pixels (512×288 space) kept around the predicted positions |
| `--full-every` | 15 | Force a full-frame group every N groups |
| `--static-px` | 2 | Run the full frame when the tracked blob has moved less than this (512×288 space); 0 turns the check off |
| `--edge-mask` | 0 | Ignore heatmap pixels this close to the frame border; see the corner artefact in the results |
| `--start`, `--end` | whole video | Frame range |
| `--fp16` | off | Half precision on a GPU |
| `--no-video` | off | Skip the annotated video |

## Example output

Three seconds of `3_4.mp4` (frames 1010 to 1100, the same as in the main README), FAST_STEM in crop mode.

**Annotated video:** the blue box is the region the model looked at, and the circle colour shows how the frame was decoded.

![FAST_STEM crop mode, annotated](assets/3_4_fast_crop_annotated.gif)

**Trajectory video:** the yellow trail is the prediction over the last 8 frames, and the green trail is the hand-labelled ball.

![FAST_STEM crop mode, trajectory](assets/3_4_fast_crop_trajectory.gif)

## Results on 3_4

All runs use `3_4.mp4` (1,786 frames, 1920×1080) and its labels `fixed_csv/3_4_fixed.csv`, scored with Step 6 at its default tolerance of 16.5 px. Every model predicts each frame once, from groups of 3 frames. The fine-tuned model was run through the same script (`--weights ../weights/wasb_pickleball.pth.zip --mode full`), so the rows differ only in the model and the crop. The tables are in [results/3_4/metrics.csv](results/3_4/metrics.csv), and at WASB's 6 px threshold in [results/3_4/metrics_6px.csv](results/3_4/metrics_6px.csv). The prediction CSVs and run summaries are in [results/3_4/](results/3_4/).

| Model | TP | TN | FP1 | FP2 | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine-tuned (original architecture) | 1444 | 302 | 2 | 3 | 35 | 99.65 | 97.63 | **98.63** |
| FAST_STEM, full frame | 1355 | 130 | 66 | 175 | 60 | 84.90 | 95.76 | 90.00 |
| FAST_STEM, crop | 1358 | 156 | 42 | 149 | 81 | 87.67 | 94.37 | 90.90 |
<!-- | FAST_STEM, full frame, `--edge-mask 2` | 1365 | 189 | 44 | 116 | 72 | 89.51 | 94.99 | 92.17 |
| FAST_STEM, crop, `--edge-mask 2` | 1353 | 202 | 40 | 103 | 88 | 90.44 | 93.89 | 92.13 | -->

Model time on the same video, on a 2-thread CPU:

| Model | Model time per frame | Speed-up |
| --- | ---: | ---: |
| Fine-tuned (original architecture), full frame | 612 ms | 1.0× |
| FAST_STEM, full frame | 151 ms | 4.1× |
| FAST_STEM, crop | 67 ms | 9.2× |

In crop mode, 73% of the groups ran on the crop, 20% on the full frame and 7% fell back from crop to full frame. Crop and full-frame predictions agree on whether the ball is visible in 96.7% of frames, and on its position (within 6 px) in 98.6% of the frames where both see it.

One model call, measured with `python benchmark_speed.py` on the same CPU:

| Model call | GMACs | ms per call | Speed-up |
| --- | ---: | ---: | ---: |
| Original WASB, full frame 512×288 | 28.15 | 1473 | 1.0× |
| FAST_STEM, full frame 512×288 | 7.19 | 384 | 3.8× |
| FAST_STEM, crop 192×128 | 1.20 | 71 | 20.8× |

A crop call is 20.8 times cheaper, but the whole pipeline gains less, because some groups still need the full frame.

**What the numbers show**

- **The crop costs no accuracy.** Crop mode scores the same as full-frame FAST_STEM, slightly higher in fact, while running the model 2.3 times faster.
- **The FAST_STEM weights are less accurate than the fine-tuned model on this video:** F1 90.0 against 98.6. Most of the gap is FP2, a ball reported when there is none.
- **Most FP2 come from one place.** 152 of the 175 FP2 in full-frame mode are in the top-right corner of the frame, around (1845, 4), where the edge of the crowd moves. The fine-tuned model never fires there. `--edge-mask 2` removes part of them (F1 92.2), but the real fix is in training: more clips with crowd at the frame edge, or more frames without a ball.
- **The crop path needed the stationary-blob check.** Without it, the tracker locked onto that corner blob, the crop stayed on it, and crop mode scored F1 82.0. With the check, it scores 90.9.
- It is not known which clips each model was trained on. If `3_4` was in the fine-tuned model's training set, this comparison favours it. Compare the two on a clip that neither model saw before drawing a conclusion.

## Evaluate and visualise

```bash
# Step 5: predict on many videos, optionally comparing modes or weights
python Step5-Predict/make_predictions.py vidoes --modes crop full

# Step 6: precision, recall, F1 and accuracy against the fixed labels
python Step6-Performance/model_performance.py fixed_csv/1_fixed.csv

# Step 7: draw the ball trajectory, with the labels for comparison
python Step7-Trajectory/show_trajectory.py vidoes/1.mp4 predictions/1/crop/1_pred.csv --labels fixed_csv/1_fixed.csv
```

See the README in each folder for details.

## Repository structure

| Path | Description |
| --- | --- |
| `Step1-Frames/` | Extract frames from videos |
| `Step2-Labelling/` | Label ball positions |
| `Step3-FixLabels/` | Convert labels to original-frame pixel coordinates |
| `Step4-Model_Training/` | FAST_STEM training notebook ([on Kaggle](https://www.kaggle.com/code/kevithmannage/fast-stem-wsab)) |
| `Step5-Predict/` | Batch predictions, optionally comparing modes or weights; Kaggle crop-prediction notebook |
| `Step6-Performance/` | Precision, recall, F1 and accuracy against labels |
| `Step7-Trajectory/` | Ball trajectory video |
| `vidoes/` | Source videos (not committed) |
| `frames/` | Extracted video frames (not committed) |
| `csv/` | Raw annotation CSV files (not committed) |
| `fixed_csv/` | Converted training-label CSV files (not committed) |
| `predictions/` | Inference output (not committed) |
| `weights/` | FAST_STEM model weights |
| `results/` | Example run on `3_4.mp4`: prediction CSVs, run summaries and scores |
| `assets/` | Example output previews and architecture diagrams used in this README |
| `tools/make_diagrams.py` | Regenerate the architecture diagrams |
| `infer_video.py` | Run inference (crop or full frame) and create annotated outputs |
| `model.py` | FAST_STEM config, the HRNet code (verbatim from WASB) and the weight loader |
| `benchmark_speed.py` | Compute and time of one model call |
| `annotate_from_csv.py` | Re-draw the annotated video from a prediction CSV |
| `convert_pred_to_label_csv.py` | Turn predictions into a labelling-tool CSV for correction |

`tools/make_diagrams.py` reuses the drawing code in the main project's `docs/make_architecture_diagrams.py`.

## Credits

This project builds on [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) and uses its pre-trained tennis model weights as the starting point for pickleball fine-tuning. Steps 5 to 7 follow [TrackNet-Pickleball](https://github.com/AndrewDettor/TrackNet-Pickleball).
