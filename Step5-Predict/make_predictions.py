"""
Step 5 - batch predictions with FAST_STEM.

Runs infer_video.py on one or more videos, with one or more weight files
and one or more modes (crop / full), and writes one prediction CSV per
(video, version). Same idea as the main project's Step5-Predict/make_predictions.py.

Each run writes:
    predictions/<stem>/<version>/<stem>_pred.csv       Frame,Visibility,X,Y,Score,Source
    predictions/<stem>/<version>/<stem>_annotated.mp4
    predictions/<stem>/<version>/run_summary.json

The version name is the mode (crop, full) for the default weights, NAME for
--weights NAME=PATH with one mode, and NAME_<mode> with several modes.

Usage (run from the FastStem folder):
    # FAST_STEM, crop mode, every video in vidoes/
    python Step5-Predict/make_predictions.py vidoes

    # crop and full frame
    python Step5-Predict/make_predictions.py vidoes/3_4.mp4 --modes crop full

    # FAST_STEM vs the main project's fine-tuned weights, full frame
    python Step5-Predict/make_predictions.py vidoes/3_4.mp4 --modes full \\
        --weights fast=weights/wasb_fast_stem.pth.zip finetune=finetune

    # anything after "--" is passed straight to infer_video.py
    python Step5-Predict/make_predictions.py vidoes -- --edge-mask 2 --no-video

Special weights values: "finetune" = ../weights/wasb_pickleball.pth.zip and
"tennis" = ../weights/wasb_tennis_best.pth.tar, from the main project.
"""
import argparse
import glob
import os.path as osp
import subprocess
import sys
import time

FAST_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
INFER_SCRIPT = osp.join(FAST_ROOT, "infer_video.py")
MAIN_WEIGHTS = osp.join(osp.dirname(FAST_ROOT), "weights")
SPECIAL = {"finetune": osp.join(MAIN_WEIGHTS, "wasb_pickleball.pth.zip"),
           "tennis": osp.join(MAIN_WEIGHTS, "wasb_tennis_best.pth.tar")}
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def collect_videos(inputs):
    videos = []
    for item in inputs:
        if osp.isdir(item):
            videos += [p for p in sorted(glob.glob(osp.join(item, "*"))) if p.lower().endswith(VIDEO_EXTS)]
        elif osp.isfile(item):
            videos.append(item)
        else:
            sys.exit(f"not found: {item}")
    if not videos:
        sys.exit("no videos found")
    return videos


def parse_weights(specs):
    """['fast=path', 'finetune=finetune'] -> [('fast', 'path'), ('finetune', '../weights/...')]"""
    if not specs:
        return [(None, None)]                  # None -> infer_video.py uses weights/wasb_fast_stem.pth.zip
    out = []
    for spec in specs:
        if "=" not in spec:
            sys.exit(f"--weights entries must look like NAME=PATH, got: {spec}")
        name, path = (s.strip() for s in spec.split("=", 1))
        path = SPECIAL.get(path, path)
        if not osp.exists(path):
            sys.exit(f"weights not found: {path}")
        out.append((name, path))
    return out


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="video files and/or folders of videos")
    ap.add_argument("--weights", nargs="+", default=None, metavar="NAME=PATH",
                    help="weight versions to compare (default: weights/wasb_fast_stem.pth.zip)")
    ap.add_argument("--modes", nargs="+", choices=["crop", "full"], default=["crop"],
                    help="inference modes to run (default: crop)")
    ap.add_argument("--out-root", default="predictions", help="root output folder (default: predictions)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a (video, version) pair whose prediction CSV already exists")
    args = ap.parse_args(argv)

    videos = collect_videos(args.inputs)
    versions = parse_weights(args.weights)
    runs = []
    for name, weights in versions:
        for mode in args.modes:
            vname = mode if name is None else (name if len(args.modes) == 1 else f"{name}_{mode}")
            runs.append((vname, weights, mode))

    print(f"{len(videos)} video(s) x {len(runs)} version(s): {', '.join(r[0] for r in runs)}")
    summary = []
    for video in videos:
        stem = osp.splitext(osp.basename(video))[0]
        for vname, weights, mode in runs:
            out_dir = osp.join(args.out_root, stem, vname)
            csv_path = osp.join(out_dir, f"{stem}_pred.csv")
            if args.skip_existing and osp.exists(csv_path):
                print(f"[skip] {csv_path} exists")
                summary.append((stem, vname, "skipped", csv_path))
                continue
            cmd = [sys.executable, INFER_SCRIPT, osp.abspath(video), "--mode", mode,
                   "--out-dir", osp.abspath(out_dir)]
            if weights:
                cmd += ["--weights", osp.abspath(weights)]
            cmd += passthrough
            print(f"\n=== {stem} / {vname} ===")
            print(" ".join(cmd))
            t0 = time.time()
            ret = subprocess.call(cmd)
            status = "ok" if ret == 0 else f"failed (exit {ret})"
            summary.append((stem, vname, f"{status}, {time.time() - t0:.0f}s", csv_path))

    print("\nsummary:")
    for stem, vname, status, path in summary:
        print(f"  {stem:<20} {vname:<14} {status:<20} {path}")
    if any("failed" in s[2] for s in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
