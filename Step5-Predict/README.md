# Step 5 - Predict (FAST_STEM)

Runs `infer_video.py` on one or more videos, with one or more sets of weights and one or more modes, and writes one prediction CSV per video and version. Run it from the `FastStem` folder.

```bash
# FAST_STEM in crop mode, every video in vidoes/
python Step5-Predict/make_predictions.py vidoes

# crop and full frame, to compare them
python Step5-Predict/make_predictions.py vidoes/3_4.mp4 --modes crop full

# FAST_STEM vs the main project's fine-tuned weights, full frame
python Step5-Predict/make_predictions.py vidoes/3_4.mp4 --modes full \
    --weights fast=weights/wasb_fast_stem.pth.zip finetune=finetune

# options after "--" go straight to infer_video.py
python Step5-Predict/make_predictions.py vidoes -- --edge-mask 2 --no-video
```

The weights values `finetune` and `tennis` mean the main project's `../weights/wasb_pickleball.pth.zip` and `../weights/wasb_tennis_best.pth.tar`. `infer_video.py` reads the architecture from the checkpoint, so original-architecture weights also work.

Output for each video and version, under `predictions/<video>/<version>/`:

| File | Contents |
| --- | --- |
| `<video>_pred.csv` | `Frame,Visibility,X,Y,Score,Source` in original-frame pixels. `Source` is `crop`, `full` or `fallback` |
| `<video>_annotated.mp4` | Source video with the ball circle, trail, crop box and decoding mode |
| `run_summary.json` | Settings, how the groups were processed, and model time per frame |

The version is the mode (`crop`, `full`) for the default weights, `NAME` for `--weights NAME=PATH` with one mode, and `NAME_<mode>` with several.

On a 2-thread CPU, FAST_STEM takes about 67 ms of model time per frame in crop mode and 151 ms in full-frame mode, against 612 ms for the original architecture.

## Kaggle notebook

[wasb_fast_crop_predict.ipynb](wasb_fast_crop_predict.ipynb) runs the same crop prediction on a Kaggle GPU. Set `VIDEO_PATH` and `MODEL_PATH` in the first cell. With `COMPARE_FULL = True` it also runs full-frame prediction and reports the agreement and speed-up; set `GT_CSV` to also score both against your labels. It does not have the stationary-blob check (`--static-px`) that `infer_video.py` has.
