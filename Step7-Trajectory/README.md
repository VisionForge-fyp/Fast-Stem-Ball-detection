# Step 7 - Trajectory

Draws the ball's path over the last few frames on every frame of the video. No GPU needed. The script is the main project's, unchanged; run it from the `FastStem` folder.

```bash
python Step7-Trajectory/show_trajectory.py vidoes/3_4.mp4 predictions/3_4/crop/3_4_pred.csv

# compare with the ground truth: prediction in yellow, label in green
python Step7-Trajectory/show_trajectory.py vidoes/3_4.mp4 predictions/3_4/crop/3_4_pred.csv --labels fixed_csv/3_4_fixed.csv

# a folder of frames from Step 1 works in place of the video
python Step7-Trajectory/show_trajectory.py frames/3_4_frames predictions/3_4/crop/3_4_pred.csv --fps 30
```

The video is saved as `<video>_trajectory.mp4` next to the prediction CSV, or wherever `--out` points.

| Option | Default | Meaning |
| --- | --- | --- |
| `--trail` | 8 | Number of frames in the trail |
| `--style` | `comet` | `comet`, `dots`, `line`, or `rings` for plain yellow rings |
| `--start`, `--end` | whole video | Frame range to render |
| `--save-frames` | off | Also save each frame as a PNG |

Frames with no ball leave a gap in the trail.

![Trajectory, FAST_STEM crop mode](../assets/3_4_fast_crop_trajectory.gif)
