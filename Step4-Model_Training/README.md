# Step 4 - Model Training (FAST_STEM)

[wasb_fast_stem_train.ipynb](wasb_fast_stem_train.ipynb) fine-tunes WASB's HRNet on the labels from Step 3. With `FAST_STEM = True` (the default in this notebook) it trains the faster architecture; with `False`, the original one. Run it on Kaggle with a GPU. It is also available on Kaggle: [fast-stem-wsab](https://www.kaggle.com/code/kevithmannage/fast-stem-wsab).

| `FAST_STEM` | Architecture | Compute per model call |
| --- | --- | --- |
| `False` | original WASB: stem stride `[1, 1]`, every stage at 288×512 | 28.15 GMACs |
| `True` | stem stride `[2, 1]`, every stage at 144×256, one 4×4 transposed conv upsamples to 288×512 | 7.19 GMACs |

## Before running

1. Settings → Accelerator → GPU.
2. Add each clip's fixed labels (`fixed_csv/<clip>_fixed.csv` from Step 3) and its frames folder (from Step 1) as Kaggle inputs, and list them in `CLIPS` (section 6). With 2 or more clips, whole clips are held out for testing; with 1 clip, the notebook splits it in time, and the test score will be optimistic.
3. Add the starting weights as a Kaggle input and set `WASB_WEIGHTS_PATH` (section 3). The weights in `../weights/` were trained from the main project's fine-tuned pickleball model. With `FAST_STEM = True`, all existing layers load and only the new upsample layer starts from random weights.

## What it does

- **Section 6b and 8:** draws the labels on the frames and the targets on the warped frames. Check that the red ring and the target disc sit on the ball before training.
- **Section 9:** two-stage training. Stage 1 freezes the stem and Stage 1 (the new upsample layer learns here); stage 2 trains everything at a lower learning rate. The best epoch is chosen by F1 on the test clips. Two additions to the main project's notebook:
  - exact target centres (`EXACT_TARGET_CENTER`), instead of rounding the label down to a whole pixel;
  - hard-example mining: every 3 epochs, the training frames the model gets wrong are shown to it 3 times as often.
- **Section 10:** evaluation (TP, FP1, FP2, FN, TN, precision, recall, F1) and the online tracker.
- **Section 11:** export.

## Output

| File (under `/kaggle/working/`) | Contents |
| --- | --- |
| `wasb_fast_stem.pth.tar` | Weights, config and the centre offset measured in training (`wasb_pickleball_final.pth.tar` with `FAST_STEM = False`) |
| `wasb_fast_stem.onnx` | ONNX copy, sigmoid included |
| `runs/history.csv`, `runs/per_epoch_metrics_*.csv`, `runs/per_epoch_charts.png` | Per-epoch losses and metrics |
| `runs/stage2/wrong_train_frames_ep*.csv` | Training frames the model got wrong, for checking the labels |

Save the weights as `weights/wasb_fast_stem.pth.zip` to use them in Step 5. `infer_video.py` adds the stored centre offset to every detection, as the notebook does when it measures F1.
