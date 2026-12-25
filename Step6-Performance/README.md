# Step 6 - Performance

Scores prediction CSVs from Step 5 against the fixed labels from Step 3. No GPU needed. The script is the main project's, unchanged; run it from the `FastStem` folder.

```bash
# prediction CSVs are found automatically under predictions/<video>/
# (for example predictions/3_4/crop/ and predictions/3_4/full/)
python Step6-Performance/model_performance.py fixed_csv/3_4_fixed.csv

# all labelled videos, with separate scores for two frame ranges
python Step6-Performance/model_performance.py fixed_csv/*.csv --range all 0:500 500:

# explicit files
python Step6-Performance/model_performance.py fixed_csv/3_4_fixed.csv --pred crop=predictions/3_4/crop/3_4_pred.csv full=predictions/3_4/full/3_4_pred.csv
```

Each labelled frame gets one outcome:

| Outcome | Label | Prediction |
| --- | --- | --- |
| TP | ball | ball within tolerance |
| FP1 | ball | ball, but too far away |
| FP2 | no ball | ball |
| FN | ball | no ball |
| TN | no ball | no ball |

- **Accuracy** is (TP + TN) / all frames.
- **Precision** is TP / (TP + FP1 + FP2).
- **Recall** is TP / (TP + FN). Add `--strict` to also count FP1 as a miss.
- **F1** is the harmonic mean of precision and recall.

The tolerance is 0.0075 of the frame diagonal, which is 16.5 px at 1920x1080. Change it with `--tol`, or give pixels with `--tol-px`. The frame size is read from `vidoes/<video>.*` or `frames/<video>_frames/`.

Other options:

- `--detections-only` counts tracker guesses as "no ball". FAST_STEM predictions never contain guesses, so it changes nothing here.
- `--per-frame` writes each frame's outcome and pixel error next to the prediction CSV.

Results are printed and saved to `predictions/metrics.csv`, which replaces the previous table; pass `--out` to keep it. The scores for `vidoes/3_4.mp4` are in [../results/3_4/metrics.csv](../results/3_4/metrics.csv).
