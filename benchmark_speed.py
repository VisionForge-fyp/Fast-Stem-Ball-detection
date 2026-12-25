"""
Compute and speed of one model call (3 frames in, 3 heatmaps out, batch 1):
original WASB on the full frame vs FAST_STEM on the full frame and on a crop.

    python benchmark_speed.py
    python benchmark_speed.py --runs 50 --crop 192x128 --threads 4

Weights are random: speed does not depend on them.
"""
import argparse
import os.path as osp
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import model as M  # noqa: E402


def gmacs(m, x):
    tot = [0]

    def hook(mod, i, o):
        if isinstance(mod, nn.Conv2d):
            tot[0] += o.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        else:                                            # ConvTranspose2d
            tot[0] += i[0].numel() * mod.out_channels * mod.kernel_size[0] * mod.kernel_size[1]
    hs = [mod.register_forward_hook(hook) for mod in m.modules()
          if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d))]
    with torch.no_grad():
        m(x)
    for h in hs:
        h.remove()
    return tot[0] / 1e9


def ms_per_call(m, x, runs, device):
    with torch.no_grad():
        for _ in range(5):
            m(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(runs):
            m(x)
        if device == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--crop", default="192x128", help="crop W x H in 512x288 space")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: torch's choice)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cw, ch = (int(v) for v in args.crop.lower().split("x"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name(0) if device == "cuda" else f"CPU, {torch.get_num_threads()} threads"
    full = torch.randn(1, 3 * M.FRAMES_IN, M.INP_H, M.INP_W, device=device)
    crop = full[:, :, :ch, :cw].contiguous()

    rows = []
    for label, fast, x in (("original WASB, full frame 512x288", False, full),
                           ("FAST_STEM, full frame 512x288", True, full),
                           (f"FAST_STEM, crop {cw}x{ch}", True, crop)):
        m = M.build_model(M.cfg_variant(fast)).to(device).eval()
        rows.append((label, gmacs(m, x), ms_per_call(m, x, args.runs, device),
                     sum(p.numel() for p in m.parameters())))
    base = rows[0][2]
    print(f"device: {name} | torch {torch.__version__} | {args.runs} runs per row\n")
    print(f"| Model call | GMACs | ms per call | ms per frame | speed-up | params |")
    print(f"|---|---:|---:|---:|---:|---:|")
    for label, g, t, p in rows:
        print(f"| {label} | {g:.2f} | {t:.1f} | {t / 3:.1f} | {base / t:.1f}x | {p:,} |")


if __name__ == "__main__":
    main()
