#!/usr/bin/env python3
"""Draw the FAST_STEM README diagrams (SVG) from the config in model.py.

Reuses the drawing code of docs/make_architecture_diagrams.py (the original WASB
diagrams) and adds what FAST_STEM changes: the stride-2 stem, branches at half the
resolution, the transposed-conv upsample before the head, and the crop pipeline
of infer_video.py. Parameter counts are checked against the checkpoint.

    python tools/make_diagrams.py   (from the FastStem folder)

Output: assets/architecture/*.svg
"""
import argparse
import copy
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = os.path.dirname(HERE)
REPO = os.path.dirname(FAST)
BASE = os.path.join(REPO, "docs", "make_architecture_diagrams.py")
if not os.path.exists(BASE):
    raise SystemExit(f"{BASE} not found: this script reuses its drawing code")

_spec = importlib.util.spec_from_file_location("wasb_diagrams", BASE)
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

Svg, tensor, arrow, header, kspec, fmt = D.Svg, D.tensor, D.arrow, D.header, D.kspec, D.fmt
box, diamond, link, colx = D.box, D.diamond, D.link, D.colx
MUTED, PAL, ROW_H, HEAD_H = D.MUTED, D.PAL, D.ROW_H, D.HEAD_H

# a taller block for tensors at the full 288x512 input resolution
ROW_H["F"] = 118
PAL["F"] = PAL[0]


class FastNet(D.Net):
    """D.Net plus the FAST_STEM upsample layer (DECONV)."""

    def __init__(self, cfg):
        c = copy.deepcopy(cfg)
        dec = c["model"]["MODEL"]["EXTRA"]["DECONV"]
        self.n_deconv, self.deconv_k = dec["NUM_DECONVS"], dec["KERNEL_SIZE"]
        assert self.n_deconv == 1, "FAST_STEM diagrams draw exactly one upsample layer"
        dec["NUM_DECONVS"] = 0                       # D.Net refuses deconv layers
        super().__init__(c)
        self.stem_s = self.stem_strides[0] * self.stem_strides[1]

    def res_label(self, b):
        h, w = self.res(b)
        return f"1/{self.stem_s * 2 ** b} · {h}×{w}"

    def params(self):
        p = super().params()
        c, k = self.final_c, self.deconv_k[0]
        p["deconv_layers"] = c * c * k * k + D.bn_p(c)     # ConvTranspose2d (no bias) + BN
        return p


def bands_fast(svg, net, width):
    """B0 band tall enough for full-resolution tensors, then B1..B3 as usual."""
    cys, y = {}, HEAD_H
    for b in range(4):
        h = ROW_H["F"] if b == 0 else ROW_H[b]
        d = 0.42 * h
        band = 14 + d + h + 50
        svg.rect(8, y, width - 16, band, fill=PAL[b][4], rx=4)
        cy = y + 14 + d + h / 2
        svg.text(26, cy - 2, f"B{b}", size=17, weight=700, fill=PAL[b][3], anchor="start")
        svg.text(26, cy + 14, net.res_label(b), size=9.5, fill=MUTED, anchor="start", mono=True)
        cys[b] = cy
        y += band + 8
    return cys, y


def full_note(net):
    return f"{net.H}×{net.W}"


# ===========================================================================
# Diagrams
# ===========================================================================
def d_overview(net, P, out):
    W = colx(7) + 90
    svg = Svg(W, 0)
    st4 = net.stages[-1]
    groups = [(0, 0, "Input", None), (1, 1, "Stem", fmt(P["stem"]) + " p"),
              (2, 2, "Stage 1", fmt(P["layer1"]) + " p")]
    for c, st in zip((3, 4, 5), net.stages):
        k = st["k"]
        groups.append((c, c, f"Stage {k}", fmt(P[f"transition{k - 1}"] + P[f"stage{k}"]) + " p"))
    groups += [(6, 6, "Upsample", fmt(P["deconv_layers"]) + " p"),
               (7, 7, "Head", fmt(P["final_layers"]) + " p")]
    header(svg, groups)
    cys, yend = bands_fast(svg, net, W)

    T = {(0, 0): tensor(svg, colx(0), cys[0], net.cin, "F", "in", f"{net.cin} ch",
                        [f"{net.frames_in} RGB frames", full_note(net)])}
    T[(1, 0)] = tensor(svg, colx(1), cys[0], net.stem, 0, None, f"{net.stem} ch")
    T[(2, 0)] = tensor(svg, colx(2), cys[0], net.s1_out, 0, None, f"{net.s1_out} ch")
    for c, st in zip((3, 4, 5), net.stages):
        for b, ch in enumerate(st["chans"]):
            unused = st is st4 and b > 0
            T[(c, b)] = tensor(svg, colx(c), cys[b], ch, b, None, f"{ch} ch",
                               "not used by head" if unused else None, faded=unused)
    T[(6, 0)] = tensor(svg, colx(6), cys[0], net.final_c, "F", None, f"{net.final_c} ch", full_note(net))
    T[(7, 0)] = tensor(svg, colx(7), cys[0], net.frames_out, "F", "out", f"{net.frames_out} ch",
                       ["heatmaps", full_note(net)])

    arrow(svg, T[(0, 0)], T[(1, 0)], "2× conv", "s2, then s1")
    arrow(svg, T[(1, 0)], T[(2, 0)], "Bottleneck", "1×1·3×3·1×1")
    for c, st in zip((3, 4, 5), net.stages):
        for b in range(len(st["prev"])):
            arrow(svg, T[(c - 1, b)], T[(c, b)], f"{st['blocks']}× Basic", "+ fuse")
        for b in range(len(st["prev"]), len(st["chans"])):
            last = len(st["prev"]) - 1
            D.curve(svg, T[(c - 1, last)], T[(c, b)], "3×3 · s2", f"{st['prev'][last]}→{st['chans'][b]}")
    arrow(svg, T[(5, 0)], T[(6, 0)], "4×4 deconv", "s2 · BN · ReLU")
    arrow(svg, T[(6, 0)], T[(7, 0)], *kspec(net.final_c, net.frames_out, net.final_k, bias=True))
    svg.h = yend
    svg.save(out)


def d_stem_stage1(net, P, out):
    W = colx(5) + 90
    svg = Svg(W, 0)
    header(svg, [(0, 0, "Input", None), (1, 2, "Stem", fmt(P["stem"]) + " p"),
                 (3, 5, "Layer1 = Stage 1 (Bottleneck)", fmt(P["layer1"]) + " p")])
    h, d = ROW_H["F"], 0.42 * ROW_H["F"]
    band = 14 + d + h + 50
    svg.rect(8, HEAD_H, W - 16, band, fill=PAL[0][4], rx=4)
    y = HEAD_H + 14 + d + h / 2
    svg.text(26, y - 2, "B0", size=17, weight=700, fill=PAL[0][3], anchor="start")
    svg.text(26, y + 14, net.res_label(0), size=9.5, fill=MUTED, anchor="start", mono=True)
    p = net.s1_planes
    t0 = tensor(svg, colx(0), y, net.cin, "F", "in", f"{net.cin} ch",
                [f"{net.frames_in} RGB frames", full_note(net)])
    t1 = tensor(svg, colx(1), y, net.stem, 0, None, f"{net.stem} ch", f"{net.res(0)[0]}×{net.res(0)[1]}")
    t2 = tensor(svg, colx(2), y, net.stem, 0, None, f"{net.stem} ch")
    t3 = tensor(svg, colx(3), y, p, 0, None, f"{p} ch")
    t4 = tensor(svg, colx(4), y, p, 0, None, f"{p} ch")
    skip = f"+ skip {net.s1_out} k 1×1×{net.stem}" if net.stem != net.s1_out else "+ skip"
    t5 = tensor(svg, colx(5), y, net.s1_out, 0, None, f"{net.s1_out} ch", skip)
    arrow(svg, t0, t1, *kspec(net.cin, net.stem, 3, net.stem_strides[0]))
    arrow(svg, t1, t2, *kspec(net.stem, net.stem, 3, net.stem_strides[1]))
    arrow(svg, t2, t3, *kspec(net.stem, p, 1))
    arrow(svg, t3, t4, *kspec(p, p, 3))
    arrow(svg, t4, t5, *kspec(p, net.s1_out, 1))
    svg.h = HEAD_H + band
    svg.save(out)


def d_head_decode(net, P, out):
    bw, gap = 150, 24
    steps = [["Peak > 0.5?", "else: no ball", "in this heatmap"],
             ["Binarise", "heat > 0.5"],
             ["Connected", "components", "one blob each"],
             ["Blob centre", "heat-weighted mean", "score = Σ heat"],
             ["Inverse affine", "heatmap → original", "frame pixels"]]
    W = max(30 + len(steps) * (bw + gap) - gap + 40, colx(4) + 240)
    svg = Svg(W, 0)
    header(svg, [(0, 0, "Stage 4 · B0", None),
                 (1, 1, "Upsample", fmt(P["deconv_layers"]) + " p"),
                 (2, 2, "Head", fmt(P["final_layers"]) + " p"),
                 (3, 3, "Sigmoid", None)])
    h, d = ROW_H["F"], 0.42 * ROW_H["F"]
    band = 14 + d + h + 50
    svg.rect(8, HEAD_H, W - 16, band, fill=PAL[0][4], rx=4)
    cy = HEAD_H + 14 + d + h / 2
    svg.text(26, cy - 2, "B0", size=17, weight=700, fill=PAL[0][3], anchor="start")
    c = net.final_c
    a = tensor(svg, colx(0), cy, c, 0, None, f"{c} ch", [f"{net.res(0)[0]}×{net.res(0)[1]}", "fused B0"])
    b = tensor(svg, colx(1), cy, c, "F", None, f"{c} ch", full_note(net))
    l = tensor(svg, colx(2), cy, net.frames_out, "F", "out", f"{net.frames_out} ch", "logits")
    hm = tensor(svg, colx(3), cy, net.frames_out, "F", "out", f"{net.frames_out} heatmaps",
                ["one per input frame", full_note(net)])
    k = net.deconv_k[0]
    arrow(svg, a, b, f"{c} kernels", f"{k}×{k}×{c} · s2 ↑")
    arrow(svg, b, l, *kspec(c, net.frames_out, net.final_k, bias=True))
    arrow(svg, l, hm, "σ", "0…1")
    nx = colx(4) - 50
    svg.text(nx, cy + 26, "Transposed conv + BN + ReLU doubles the", size=10.5, fill=MUTED, anchor="start")
    svg.text(nx, cy + 42, f"resolution: {net.res(0)[0]}×{net.res(0)[1]} → {net.H}×{net.W}.", size=10.5,
             fill=MUTED, anchor="start")
    svg.text(nx, cy + 58, "Decoding is the same as original WASB.", size=10.5, fill=MUTED, anchor="start")

    y = HEAD_H + band + 8
    by = y + 50
    svg.text(30 + bw + 10, by - 18, "Decoding each heatmap (crop or full frame)", size=13, weight=700,
             anchor="start")
    prev = None
    for kk, s in enumerate(steps):
        bx = box(svg, 30 + kk * (bw + gap), by, bw, 76, s, size=11)
        if prev:
            link(svg, [(prev["r"] + 2, bx["cy"]), (bx["l"] - 4, bx["cy"])])
        prev = bx
    svg.path(f"M{hm['right'] + 5:.1f},{hm['cy']:.1f} H{W - 22:.1f} V{y + 6:.1f} "
             f"H{30 + bw / 2:.1f} V{by - 4:.1f}")
    svg.h = by + 96
    svg.save(out)


def d_crop_pipeline(out):
    W, H = 1420, 790
    svg = Svg(W, H)
    svg.text(22, 28, "Crop (ROI) inference, per group of 3 frames (infer_video.py --mode crop)",
             size=15, weight=700, anchor="start")
    svg.text(22, 46, "defaults: --crop-w 192 --crop-h 128 (17% of 512×288) · --margin 24 · --full-every 15",
             size=10, fill=MUTED, anchor="start", mono=True)
    teal, grey = ("#ebf5f3", "#1f7a6d"), ("#ffffff", "#8c959f")
    x, w = 22, 220
    v = box(svg, x, 70, w, 56, ["Video", "read frames in order"], *teal)
    g = box(svg, x, 150, w, 56, ["Group of 3 frames", "t, t+1, t+2"], *teal)
    p = box(svg, x, 230, w, 70, ["Preprocess", "affine to 512×288", "ImageNet norm · 9×288×512"], *teal)
    t = box(svg, x, 324, w, 70, ["Tracker predicts", "ball in t, t+1, t+2", "x linear · y parabola"], *teal)
    for a, b in ((v, g), (g, p), (p, t)):
        link(svg, [(a["cx"], a["b"] + 2), (b["cx"], b["t"] - 4)])
    d1 = diamond(svg, x + w / 2, 495, 250, 140,
                 ["Crop fits?", "3 predictions + margin", "inside 192×128,", "no periodic check due"])
    link(svg, [(t["cx"], t["b"] + 2), (d1["cx"], d1["t"] - 4)])

    # crop lane
    cy = d1["cy"]
    svg.rect(262, cy - 72, 1000, 144, fill="#eef3fb", rx=6)
    svg.text(274, cy - 56, "crop path (fast)", size=10.5, weight=700, fill="#2f5fb3", anchor="start")
    c1 = box(svg, 290, cy - 42, 190, 84, ["Cut the crop", "9×128×192 at (x0, y0)", "x0, y0 multiples of 8"],
             *grey)
    c2 = box(svg, 510, cy - 42, 200, 84, ["FAST_STEM on crop", "3 heatmaps 128×192", "≈ 1/4 of the compute"],
             *grey)
    d2 = diamond(svg, 860, cy, 240, 130, ["Ball found?", "in at least 1 of 3 heatmaps,", "no blob touching",
                                          "an inner crop edge"])
    c3 = box(svg, 1020, cy - 42, 220, 84, ["Shift back", "x = x_crop + x0", "y = y_crop + y0"], *grey)
    link(svg, [(d1["r"] + 2, cy), (c1["l"] - 4, cy)], "yes", dy=-8)
    link(svg, [(c1["r"] + 2, cy), (c2["l"] - 4, cy)])
    link(svg, [(c2["r"] + 2, cy), (d2["l"] - 4, cy)])
    link(svg, [(d2["r"] + 2, cy), (c3["l"] - 4, cy)], "yes", dy=-8)

    # full lane
    fy = 680
    svg.rect(262, fy - 62, 1000, 124, fill="#f6f8fa", rx=6)
    svg.text(274, fy - 46, "full-frame path", size=10.5, weight=700, fill=MUTED, anchor="start")
    f1 = box(svg, 510, fy - 38, 200, 76, ["FAST_STEM on full frame", "3 heatmaps 288×512"], *grey)
    f2 = box(svg, 1020, fy - 38, 220, 76, ["Decode", "heat-weighted blob centre"], *grey)
    link(svg, [(d1["cx"], d1["b"] + 2), (d1["cx"], fy), (f1["l"] - 4, fy)])
    for k, line in enumerate(["no: start, ball lost,", "moving too fast for", "one crop, or periodic"]):
        svg.text(d1["cx"] - 10, d1["b"] + 34 + 15 * k, line, size=10.5, weight=700, fill=MUTED, anchor="end")
    link(svg, [(d2["cx"], d2["b"] + 2), (d2["cx"], fy - 70), (f1["cx"] + 40, fy - 70),
               (f1["cx"] + 40, f1["t"] - 4)], "no: fallback, same group", at=1, dy=-6)
    link(svg, [(f1["r"] + 2, fy), (f2["l"] - 4, fy)])

    # output + tracker update
    o = box(svg, 1280, 470, 120, 230, ["Output", "inverse affine", "→ video pixels", "",
                                        "CSV row", "per frame"], fill="#fdecec", stroke="#b3363b")
    link(svg, [(c3["r"] + 2, cy), (o["l"] - 4, cy)])
    link(svg, [(f2["r"] + 2, fy), (o["l"] - 4, fy)])
    svg.path(f"M{o['cx']:.1f},{o['b'] + 2:.1f} V{H - 22} H12 V{t['cy']:.1f} H{t['l'] - 4:.1f}")
    svg.text(640, H - 30, "update the tracker with every detection (512 space); "
                          "reset it when a full frame finds no ball", size=10.5, weight=700,
             fill=MUTED)
    svg.save(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.path.join(FAST, "model.py"))
    ap.add_argument("--checkpoint", default=os.path.join(FAST, "weights", "wasb_fast_stem.pth.zip"))
    ap.add_argument("--out-dir", default=os.path.join(FAST, "assets", "architecture"))
    args = ap.parse_args()

    net = FastNet(D.load_cfg(args.source))
    P = net.params()
    if os.path.exists(args.checkpoint):
        D.verify(net, P, args.checkpoint)
    else:
        print(f"note: {args.checkpoint} not found, parameter counts not cross-checked")

    o = lambda n: os.path.join(args.out_dir, n)
    d_overview(net, P, o("overview.svg"))
    d_stem_stage1(net, P, o("stem_stage1.svg"))
    for st in net.stages:
        D.d_stage(net, P, st, o(f"stage{st['k']}.svg"))
    D.d_blocks(net, o("blocks.svg"))
    d_head_decode(net, P, o("head_decode.svg"))
    d_crop_pipeline(o("crop_pipeline.svg"))
    print(f"total parameters: {fmt(sum(P.values()))}")


if __name__ == "__main__":
    main()
