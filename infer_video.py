"""
Fast pickleball ball detection with the FAST_STEM WASB model: video in, CSV and
annotated video out.

Frames are processed in groups of 3 (one model call gives 3 heatmaps, as in WASB
training). Two modes:

  --mode full   the model sees the whole 512x288 frame for every group.
  --mode crop   (default) a constant-acceleration tracker predicts where the ball
                will be in the next 3 frames and the model runs only on a small
                crop around that spot (default 192x128, 17% of the frame). The
                crop result is shifted back by the crop offset, then mapped to
                original video pixels.

Crop mode runs the full frame instead when no ball is tracked, when the three
predicted positions do not fit in one crop, when the tracked blob has stopped
moving (--static-px: a fixed false blob must not hold the crop), and every
--full-every groups as a safety check. If the crop finds nothing, or the ball
touches an inner edge of the crop, the same group is run again on the full
frame (fallback).

Usage (from the FastStem folder):
    python infer_video.py vidoes/3_4.mp4                  # crop mode
    python infer_video.py vidoes/3_4.mp4 --mode full
    python infer_video.py vidoes/3_4.mp4 --compare        # both, with agreement + speed-up
    python infer_video.py vidoes/3_4.mp4 --weights ../weights/wasb_pickleball.pth.zip --mode full

Outputs, under predictions/<video_stem>/<mode>/ (or --out-dir):
    <stem>_pred.csv        Frame, Visibility, X, Y, Score, Source  (original-frame pixels,
                           the main project's format, so Step 6 and Step 7 read it)
    <stem>_annotated.mp4   ball circle, trail, crop box and mode label   (skip: --no-video)
    run_summary.json       settings, how groups were processed, timings
"""
import argparse
import json
import math
import os
import os.path as osp
import shutil
import subprocess
import sys
import time
from collections import deque

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import model as M  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
COL = {"crop": (235, 140, 30), "full": (230, 230, 230), "fallback": (40, 120, 245)}  # BGR
FULL_SIDES = (False, False, False, False)      # a full frame has no inner sides: every side is the border


# ---------------------------------------------------------------------------
# preprocessing and decoding
# ---------------------------------------------------------------------------
def prep(frame_bgr, t_in):
    """BGR frame -> normalised 3x288x512 tensor (affine warp + ToTensor + ImageNet norm)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    w = cv2.warpAffine(rgb, t_in, (M.INP_W, M.INP_H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return torch.from_numpy(((w - MEAN) / STD).transpose(2, 0, 1).copy())


def decode(hm, thr, inner_edges=(True, True, True, True), edge_mask=0):
    """WASB decode of one heatmap (crop or full): threshold, connected components,
    heat-weighted centre of the highest-mass blob.
    Returns (x, y, score, touches_inner_edge) in heatmap pixels, or None.
    inner_edges = (left, top, right, bottom): which crop sides lie inside the frame
    (for a full frame: none). edge_mask > 0 ignores that many pixels along the sides
    that are the frame border."""
    if edge_mask > 0:
        hm = hm.copy()
        L, T, R, B = inner_edges
        e = edge_mask
        if not L:
            hm[:, :e] = 0
        if not T:
            hm[:e, :] = 0
        if not R:
            hm[:, -e:] = 0
        if not B:
            hm[-e:, :] = 0
    if hm.max() <= thr:
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats((hm > thr).astype(np.uint8))
    best = None
    for k in range(1, n):
        ys, xs = np.where(lab == k)
        w = hm[ys, xs]
        s = float(w.sum())
        if best is None or s > best[2]:
            x0, y0, bw, bh = st[k][:4]
            L, T, R, B = inner_edges
            edge = ((L and x0 <= 0) or (T and y0 <= 0) or
                    (R and x0 + bw >= hm.shape[1]) or (B and y0 + bh >= hm.shape[0]))
            best = (float((xs * w).sum() / s), float((ys * w).sum() / s), s, bool(edge))
    return best


class Tracker:
    """Constant-acceleration predictor in 512x288 space: x linear, y parabolic."""

    def __init__(self, max_age=4, max_jump=60):
        self.h = deque(maxlen=8)
        self.max_age, self.max_jump = max_age, max_jump

    def reset(self):
        self.h.clear()

    def is_static(self, px):
        """True when the last >= 3 tracked points stay within px (512 space): a blob that
        does not move is not a ball in play (logo, crowd at the frame edge, a ball on the ground)."""
        if len(self.h) < 3:
            return False
        _, xs, ys = zip(*self.h)
        return max(xs) - min(xs) < px and max(ys) - min(ys) < px

    def predict(self, f):
        if len(self.h) < 2 or f - self.h[-1][0] > self.max_age:
            return None
        fs, xs, ys = (np.array(v, float) for v in zip(*self.h))
        px = np.polyfit(fs, xs, 1)
        py = np.polyfit(fs, ys, min(2, len(fs) - 1))
        return float(np.polyval(px, f)), float(np.polyval(py, f))

    def update(self, f, x, y):
        if self.h:
            lf, lx, ly = self.h[-1]
            if math.hypot(x - lx, y - ly) > self.max_jump * max(1, f - lf):
                self.h.clear()                                   # jump: new rally / wrong blob
        self.h.append((f, x, y))
        if len(self.h) >= 3:                                     # bounce or hit: y direction flipped
            (_, _, y1), (_, _, y2), (_, _, y3) = list(self.h)[-3:]
            if (y2 - y1) * (y3 - y2) < 0 and abs(y3 - y2) > 1:
                last2 = list(self.h)[-2:]
                self.h.clear()
                self.h.extend(last2)


def choose_crop(preds, cw, ch, margin):
    """Top-left (x0, y0) of a cw x ch crop holding every predicted point + margin, or None."""
    xs = [p[0] for p in preds]
    ys = [p[1] for p in preds]
    if max(xs) - min(xs) + 2 * margin > cw or max(ys) - min(ys) + 2 * margin > ch:
        return None
    if max(xs) < -margin or min(xs) > M.INP_W + margin or max(ys) < -margin or min(ys) > M.INP_H + margin:
        return None
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    x0 = int(round((cx - cw / 2) / 8) * 8)
    y0 = int(round((cy - ch / 2) / 8) * 8)
    return min(max(x0, 0), M.INP_W - cw), min(max(y0, 0), M.INP_H - ch)


class Runner:
    """Runs the model on the full input or a crop; returns sigmoid heatmaps + model ms."""

    def __init__(self, model, device, dtype, cw, ch):
        self.model, self.device, self.dtype, self.cw, self.ch = model, device, dtype, cw, ch

    def __call__(self, x, box=None):
        if box is not None:
            x0, y0 = box
            x = x[:, :, y0:y0 + self.ch, x0:x0 + self.cw]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            hm = torch.sigmoid(self.model(x)[M.SCALE0].float())[0].cpu().numpy()
        if self.device == "cuda":
            torch.cuda.synchronize()
        return hm, (time.perf_counter() - t) * 1000


# ---------------------------------------------------------------------------
# annotated video
# ---------------------------------------------------------------------------
class Annotator:
    def __init__(self, path, fps, w, h, t_inv, cw, ch, trail=12, show_box=True):
        self.path, self.tmp = path, path.replace(".mp4", "_raw.mp4")
        self.vw = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps or 30, (w, h))
        self.R = max(6, int(round(max(w, h) * 0.012)))
        self.TH = max(2, int(round(max(w, h) / 640)))
        self.FS = max(w, h) / 1600
        self.trail, self.n_trail = deque(maxlen=trail), trail
        self.t_inv, self.cw, self.ch, self.show_box = t_inv, cw, ch, show_box

    def to_orig(self, x, y):
        p = M.affine_transform(np.array([x, y], np.float32), self.t_inv)
        return int(round(p[0])), int(round(p[1]))

    def write(self, img, i, p, mode, box):
        if self.show_box and box is not None:
            x0, y0 = box
            cv2.rectangle(img, self.to_orig(x0, y0), self.to_orig(x0 + self.cw, y0 + self.ch),
                          COL["crop"], self.TH, cv2.LINE_AA)
        if p is not None:
            self.trail.append((i, int(round(p[0])), int(round(p[1]))))
        pts = [(x, y) for (f, x, y) in self.trail if i - f <= self.n_trail]
        for k in range(1, len(pts)):
            cv2.line(img, pts[k - 1], pts[k], (0, 215, 255), max(1, self.TH * k // len(pts)), cv2.LINE_AA)
        if p is not None:
            c = (int(round(p[0])), int(round(p[1])))
            cv2.circle(img, c, self.R, COL[mode], self.TH, cv2.LINE_AA)
            cv2.circle(img, c, 2, (0, 0, 255), -1, cv2.LINE_AA)
        label = f"frame {i}   ball {'YES' if p is not None else 'no'}   [{mode}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.FS, self.TH)
        cv2.rectangle(img, (10, 10), (24 + tw, 24 + th + 6), (20, 20, 20), -1)
        cv2.putText(img, label, (17, 17 + th), cv2.FONT_HERSHEY_SIMPLEX, self.FS,
                    (90, 230, 90) if p is not None else (170, 170, 170), self.TH, cv2.LINE_AA)
        self.vw.write(img)

    def close(self):
        self.vw.release()
        if shutil.which("ffmpeg"):                     # H.264 plays in browsers and on GitHub
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self.tmp, "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast",
                            "-movflags", "+faststart", self.path], check=True)
            os.remove(self.tmp)
        else:
            os.replace(self.tmp, self.path)


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------
def run_video(args, model, device, dtype):
    cap = cv2.VideoCapture(args.video)
    assert cap.isOpened(), f"cannot open {args.video}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start = max(0, args.start)
    end = min(n_total, args.end) if args.end else n_total
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    dummy = np.zeros((H0, W0, 3), np.uint8)
    t_in = M.get_transform(dummy, (M.INP_W, M.INP_H))
    t_inv = M.get_transform(dummy, (M.OUT_W, M.OUT_H), inv=1)
    to_orig = lambda x, y: tuple(float(v) for v in M.affine_transform(np.array([x, y], np.float32), t_inv))

    cw, ch = args.crop_w, args.crop_h
    cox, coy = args.center_offset                        # heatmap px, from the checkpoint (usually 0)
    run = Runner(model, device, dtype, cw, ch)
    warm = torch.zeros(1, 3 * M.FRAMES_IN, M.INP_H, M.INP_W, device=device, dtype=dtype)
    for _ in range(3):                                   # first calls are slow (cudnn, allocator)
        run(warm)
        run(warm, (0, 0))

    modes = ["crop", "full"] if args.compare else [args.mode]
    main = modes[0]
    res = {m: {} for m in modes}                         # frame -> (x, y, score) | None
    src = {m: {} for m in modes}                         # frame -> how it was decoded
    ms = {m: [] for m in modes}                          # model ms per group
    counts = {"crop": 0, "full": 0, "fallback": 0}
    why_full = {"no ball tracked": 0, "1 point tracked": 0, "predictions do not fit crop": 0,
                "tracked blob is not moving": 0, "periodic check": 0}

    if args.out_dir:                                     # one mode: exactly there; --compare: <out-dir>/<mode>
        out_dirs = {m: args.out_dir if len(modes) == 1 else osp.join(args.out_dir, m) for m in modes}
    else:
        out_dirs = {m: osp.join(args.out_root, args.stem, m) for m in modes}
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)
    ann = None
    if not args.no_video:
        ann = Annotator(osp.join(out_dirs[main], f"{args.stem}_annotated.mp4"), fps, W0, H0, t_inv,
                        cw, ch, show_box=main == "crop")

    trk = Tracker()
    since_full = args.full_every
    fi = start
    t_wall = time.perf_counter()
    bar = tqdm(total=end - start, desc=f"predicting ({'+'.join(modes)})", unit="frame")
    while fi < end:
        frames = []
        for _ in range(M.FRAMES_IN):
            if fi + len(frames) >= end:
                break
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        if not frames:
            break
        idx = list(range(fi, fi + len(frames)))
        fi += len(frames)
        while len(frames) < M.FRAMES_IN:                 # pad the last group
            frames.append(frames[-1])
        x = torch.cat([prep(f, t_in) for f in frames], 0)[None].to(device, dtype=dtype)
        hm_full = None

        # ---- crop mode (the fast path) -------------------------------------
        if "crop" in modes:
            preds = [trk.predict(i) for i in idx]
            have = all(p is not None for p in preds)
            static = have and trk.is_static(args.static_px)
            box = (choose_crop(preds, cw, ch, args.margin)
                   if have and not static and since_full < args.full_every else None)
            if box is None:
                why_full["tracked blob is not moving" if static else
                         "periodic check" if have and since_full >= args.full_every else
                         "predictions do not fit crop" if have else
                         "1 point tracked" if len(trk.h) == 1 else "no ball tracked"] += 1
            hm, t = run(x, box)
            used, off = ("crop", box) if box is not None else ("full", (0, 0))
            if box is None:
                hm_full, t_full = hm, t
                dets = [decode(hm[s], args.score_threshold, FULL_SIDES, args.edge_mask) for s in range(len(idx))]
            else:
                inner = (box[0] > 0, box[1] > 0, box[0] + cw < M.INP_W, box[1] + ch < M.INP_H)
                dets = [decode(hm[s], args.score_threshold, inner, args.edge_mask) for s in range(len(idx))]
                if all(d is None for d in dets) or any(d is not None and d[3] for d in dets):
                    hm_full, t_full = run(x)             # protect accuracy: same group, full frame
                    t += t_full
                    used, off = "fallback", (0, 0)
                    dets = [decode(hm_full[s], args.score_threshold, FULL_SIDES, args.edge_mask)
                            for s in range(len(idx))]
            counts[used] += 1
            since_full = 0 if used != "crop" else since_full + 1
            ms["crop"].append(t)
            for s, i in enumerate(idx):
                d = dets[s]
                src["crop"][i] = used
                if d is None:
                    res["crop"][i] = None
                    continue
                x512, y512 = d[0] + off[0] + cox, d[1] + off[1] + coy
                res["crop"][i] = (*to_orig(x512, y512), d[2])
                trk.update(i, x512, y512)
            if used != "crop" and not any(d is not None for d in dets):
                trk.reset()                              # ball gone: start fresh
            if ann:
                for s, i in enumerate(idx):
                    ann.write(frames[s].copy() if args.compare else frames[s], i, res["crop"][i], used,
                              box if used == "crop" else None)

        # ---- full mode (reference, or the only mode) -----------------------
        if "full" in modes:
            if hm_full is None:
                hm_full, t_full = run(x)
            ms["full"].append(t_full)
            for s, i in enumerate(idx):
                d = decode(hm_full[s], args.score_threshold, FULL_SIDES, args.edge_mask)
                res["full"][i] = None if d is None else (*to_orig(d[0] + cox, d[1] + coy), d[2])
                src["full"][i] = "full"
            if ann and main == "full":
                for s, i in enumerate(idx):
                    ann.write(frames[s], i, res["full"][i], "full", None)
        bar.update(len(idx))
    bar.close()
    cap.release()
    wall = time.perf_counter() - t_wall
    if ann:
        ann.close()

    # ---- write CSVs + summary ---------------------------------------------
    frames_done = sorted(res[main])
    n = len(frames_done)
    for m in modes:
        rows = []
        for i in frames_done:
            p = res[m][i]
            rows.append({"Frame": i, "Visibility": int(p is not None),
                         "X": round(p[0], 2) if p else "", "Y": round(p[1], 2) if p else "",
                         "Score": round(p[2], 4) if p else "", "Source": src[m][i] if p else "none"})
        pd.DataFrame(rows).to_csv(osp.join(out_dirs[m], f"{args.stem}_pred.csv"), index=False)

    summary = {"video": args.video, "frames": n, "first_frame": start, "resolution": [W0, H0],
               "weights": osp.relpath(args.weights).replace("\\", "/"), "architecture": args.arch, "center_offset": [cox, coy],
               "settings": {"crop": [cw, ch], "margin": args.margin, "full_every": args.full_every,
                            "static_px": args.static_px, "edge_mask": args.edge_mask,
                            "score_threshold": args.score_threshold},
               "device": device,
               "dtype": str(dtype).replace("torch.", ""), "wall_seconds": round(wall, 1)}
    print(f"\n{n} frames ({start}..{start + n - 1}) | {args.arch} on {device}")
    for m in modes:
        tot = float(np.sum(ms[m]))
        summary[f"{m}_model_ms_per_frame"] = round(tot / max(n, 1), 3)
        print(f"model time per frame, {m:4s} mode : {tot / max(n, 1):7.2f} ms   "
              f"({tot / 1000:.1f} s total)")
        vis = sum(res[m][i] is not None for i in frames_done)
        summary[f"{m}_ball_frames"] = vis
    if "crop" in modes:
        g = sum(counts.values())
        summary["groups"] = counts
        summary["why_full_frame"] = why_full
        print(f"groups: crop {counts['crop']} ({100 * counts['crop'] / g:.0f}%), "
              f"full {counts['full']} ({100 * counts['full'] / g:.0f}%), "
              f"fallback {counts['fallback']} ({100 * counts['fallback'] / g:.0f}%)")
        print("why the full frame was used:", why_full)
    if args.compare:
        sp = np.sum(ms["full"]) / max(np.sum(ms["crop"]), 1e-9)
        tau = 4.0 * max(W0, H0) / 1280
        both = [i for i in frames_done if res["crop"][i] and res["full"][i]]
        dist = np.array([math.hypot(res["crop"][i][0] - res["full"][i][0],
                                    res["crop"][i][1] - res["full"][i][1]) for i in both])
        same_vis = np.mean([(res["crop"][i] is None) == (res["full"][i] is None) for i in frames_done])
        summary.update({"speedup_model": round(float(sp), 2),
                        "agree_visibility_pct": round(100 * float(same_vis), 2),
                        "agree_position_pct": round(100 * float(np.mean(dist < tau)), 2) if len(dist) else None,
                        "agree_tau_px": tau,
                        "median_diff_px": round(float(np.median(dist)), 3) if len(dist) else None})
        print(f"speed-up of the model part (full / crop): x{sp:.2f}")
        print(f"crop vs full: same visible/not-visible decision on {100 * same_vis:.2f}% of frames")
        if len(dist):
            print(f"              same position (< {tau:.1f} px) on {100 * np.mean(dist < tau):.2f}% of the "
                  f"frames where both see the ball (median diff {np.median(dist):.2f} px)")
    for m in modes:
        with open(osp.join(out_dirs[m], "run_summary.json"), "w") as f:
            json.dump({**summary, "mode": m}, f, indent=2)
        print(f"saved {osp.join(out_dirs[m], args.stem + '_pred.csv')}")
    if ann:
        print(f"saved {ann.path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="source video, e.g. vidoes/3_4.mp4")
    ap.add_argument("--weights", default=M.FAST_STEM_CKPT, help="default: weights/wasb_fast_stem.pth.zip")
    ap.add_argument("--mode", choices=["crop", "full"], default="crop")
    ap.add_argument("--compare", action="store_true",
                    help="run crop AND full mode in one pass; write both CSVs and report agreement + speed")
    ap.add_argument("--crop-w", type=int, default=192, help="crop width in 512x288 space (multiple of 8)")
    ap.add_argument("--crop-h", type=int, default=128, help="crop height in 512x288 space (multiple of 8)")
    ap.add_argument("--margin", type=int, default=24, help="px (512 space) kept around the predicted points")
    ap.add_argument("--full-every", type=int, default=15, help="force a full-frame group every N groups")
    ap.add_argument("--static-px", type=float, default=2.0,
                    help="crop mode: if the last tracked points stay within this many px (512 space), "
                         "run the full frame instead of cropping around them (0 = off)")
    ap.add_argument("--edge-mask", type=int, default=0,
                    help="ignore heatmap pixels this close to the frame border (512 space; 0 = off)")
    ap.add_argument("--score-threshold", type=float, default=0.5)
    ap.add_argument("--fp16", action="store_true", help="half precision (GPU only)")
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--end", type=int, default=None, help="stop before this frame")
    ap.add_argument("--out-root", default=osp.join(osp.dirname(osp.abspath(__file__)), "predictions"),
                    help="outputs go to <out-root>/<video>/<mode>/ (default: predictions)")
    ap.add_argument("--out-dir", default=None,
                    help="write this run's files exactly here instead (with --compare: <out-dir>/<mode>/)")
    ap.add_argument("--no-video", action="store_true", help="skip the annotated video")
    args = ap.parse_args()
    assert args.crop_w % 8 == 0 and args.crop_h % 8 == 0, "crop size must be a multiple of 8"
    args.stem = osp.splitext(osp.basename(args.video))[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    model, _, args.arch, args.center_offset = M.load_model(args.weights, device)
    dtype = torch.float16 if (args.fp16 and device == "cuda") else torch.float32
    if dtype == torch.float16:
        model = model.half()
    print(f"weights: {args.weights} -> {args.arch}, "
          f"{sum(p.numel() for p in model.parameters()):,} params, {device}")
    run_video(args, model, device, dtype)


if __name__ == "__main__":
    main()
