"""
FAST_STEM WASB / HRNet: the model, its config and the weight loader.

Same HRNet as infer_video.py (verbatim from nttcom/WASB-SBDT), with two config
changes that make it about 4x cheaper:

    STEM.STRIDES  [1, 1] -> [2, 1]   the network runs at 144x256 instead of 288x512
    DECONV        0 -> 1 layer       one 4x4 stride-2 transposed conv brings branch B0
                                     back to 288x512 before the 1x1 head

The heatmap is still 288x512, so decoding, metrics and coordinates are unchanged.
Original WASB weights (no deconv_layers.* keys) also load: load_model() detects
the architecture from the checkpoint.
"""
import copy
import os.path as osp
import zipfile

import cv2
import numpy as np
import torch
import torch.nn as nn

BN_MOMENTUM = 0.1
HERE = osp.dirname(osp.abspath(__file__))
FAST_STEM_CKPT = osp.join(HERE, "weights", "wasb_fast_stem.pth.zip")

CFG = {
    "model": {
        "name": "hrnet",
        "frames_in": 3,
        "frames_out": 3,
        "inp_height": 288, "inp_width": 512,
        "out_height": 288, "out_width": 512,
        "rgb_diff": False,
        "out_scales": [0],
        "MODEL": {
            "EXTRA": {
                "FINAL_CONV_KERNEL": 1,
                "PRETRAINED_LAYERS": ["*"],
                "STEM":   {"INPLANES": 64, "STRIDES": [2, 1]},
                "STAGE1": {"NUM_MODULES": 1, "NUM_BRANCHES": 1, "BLOCK": "BOTTLENECK",
                           "NUM_BLOCKS": [1], "NUM_CHANNELS": [32], "FUSE_METHOD": "SUM"},
                "STAGE2": {"NUM_MODULES": 1, "NUM_BRANCHES": 2, "BLOCK": "BASIC",
                           "NUM_BLOCKS": [2, 2], "NUM_CHANNELS": [16, 32], "FUSE_METHOD": "SUM"},
                "STAGE3": {"NUM_MODULES": 1, "NUM_BRANCHES": 3, "BLOCK": "BASIC",
                           "NUM_BLOCKS": [2, 2, 2], "NUM_CHANNELS": [16, 32, 64],
                           "FUSE_METHOD": "SUM"},
                "STAGE4": {"NUM_MODULES": 1, "NUM_BRANCHES": 4, "BLOCK": "BASIC",
                           "NUM_BLOCKS": [2, 2, 2, 2], "NUM_CHANNELS": [16, 32, 64, 128],
                           "FUSE_METHOD": "SUM"},
                "DECONV": {"NUM_DECONVS": 1, "KERNEL_SIZE": [4], "NUM_BASIC_BLOCKS": 2},
            },
            "INIT_WEIGHTS": True,
        },
    },
    "detector": {"postprocessor": {"score_threshold": 0.5, "scales": [0],
                                    "blob_det_method": "concomp", "use_hm_weight": True}},
}

INP_W, INP_H = CFG["model"]["inp_width"], CFG["model"]["inp_height"]
OUT_W, OUT_H = CFG["model"]["out_width"], CFG["model"]["out_height"]
FRAMES_IN = CFG["model"]["frames_in"]
FRAMES_OUT = CFG["model"]["frames_out"]
SCALE0 = 0


def cfg_variant(fast_stem=True):
    """CFG for FAST_STEM (True) or the original WASB architecture (False)."""
    c = copy.deepcopy(CFG)
    E = c["model"]["MODEL"]["EXTRA"]
    E["STEM"]["STRIDES"] = [2, 1] if fast_stem else [1, 1]
    E["DECONV"]["NUM_DECONVS"] = 1 if fast_stem else 0
    E["DECONV"]["KERNEL_SIZE"] = [4] if fast_stem else []
    return c


# ===========================================================================
# HRNet — verbatim from nttcom/WASB-SBDT src/models/hrnet.py (Microsoft, MIT)
# ===========================================================================
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        return self.relu(out)


class HighResolutionModule(nn.Module):
    def __init__(self, num_branches, blocks, num_blocks, num_inchannels,
                 num_channels, fuse_method, multi_scale_output=True):
        super().__init__()
        self.num_inchannels = num_inchannels
        self.fuse_method = fuse_method
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(num_branches, blocks, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(True)

    def _make_one_branch(self, branch_index, block, num_blocks, num_channels, stride=1):
        downsample = None
        if stride != 1 or self.num_inchannels[branch_index] != num_channels[branch_index] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.num_inchannels[branch_index], num_channels[branch_index] * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(num_channels[branch_index] * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(self.num_inchannels[branch_index], num_channels[branch_index], stride, downsample)]
        self.num_inchannels[branch_index] = num_channels[branch_index] * block.expansion
        for _ in range(1, num_blocks[branch_index]):
            layers.append(block(self.num_inchannels[branch_index], num_channels[branch_index]))
        return nn.Sequential(*layers)

    def _make_branches(self, num_branches, block, num_blocks, num_channels):
        return nn.ModuleList([self._make_one_branch(i, block, num_blocks, num_channels)
                               for i in range(num_branches)])

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        num_branches, num_inchannels = self.num_branches, self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(nn.Sequential(
                        nn.Conv2d(num_inchannels[j], num_inchannels[i], 1, 1, 0, bias=False),
                        nn.BatchNorm2d(num_inchannels[i]),
                        nn.Upsample(scale_factor=2 ** (j - i), mode='nearest')))
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            outc = num_inchannels[i]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j], outc, 3, 2, 1, bias=False),
                                nn.BatchNorm2d(outc)))
                        else:
                            outc = num_inchannels[j]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j], outc, 3, 2, 1, bias=False),
                                nn.BatchNorm2d(outc), nn.ReLU(True)))
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self):
        return self.num_inchannels

    def forward(self, x):
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                y = y + x[j] if i == j else y + self.fuse_layers[i][j](x[j])
            x_fuse.append(self.relu(y))
        return x_fuse


blocks_dict = {'BASIC': BasicBlock, 'BOTTLENECK': Bottleneck}


class HRNet(nn.Module):
    def __init__(self, cfg, **kwargs):
        super().__init__()
        self._frames_in = cfg['frames_in']
        self._frames_out = cfg['frames_out']
        self._out_scales = cfg['out_scales']
        self._stem_strides = cfg['MODEL']['EXTRA']['STEM']['STRIDES']
        self._stem_inplanes = cfg['MODEL']['EXTRA']['STEM']['INPLANES']

        self.conv1 = nn.Conv2d(3 * self._frames_in, self._stem_inplanes, kernel_size=3,
                                stride=self._stem_strides[0], padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self._stem_inplanes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(self._stem_inplanes, self._stem_inplanes, kernel_size=3,
                                stride=self._stem_strides[1], padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self._stem_inplanes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        self.stage1_cfg = cfg['MODEL']['EXTRA']['STAGE1']
        num_channels = self.stage1_cfg['NUM_CHANNELS'][0]
        block = blocks_dict[self.stage1_cfg['BLOCK']]
        num_blocks = self.stage1_cfg['NUM_BLOCKS'][0]
        self.layer1 = self._make_layer(block, self._stem_inplanes, num_channels, num_blocks)
        stage1_out_channel = block.expansion * num_channels

        self.stage2_cfg = cfg['MODEL']['EXTRA']['STAGE2']
        num_channels = self.stage2_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage2_cfg['BLOCK']]
        num_channels = [num_channels[i] * block.expansion for i in range(len(num_channels))]
        self.transition1 = self._make_transition_layer([stage1_out_channel], num_channels)
        self.stage2, pre_stage_channels = self._make_stage(self.stage2_cfg, num_channels)

        self.stage3_cfg = cfg['MODEL']['EXTRA']['STAGE3']
        num_channels = self.stage3_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage3_cfg['BLOCK']]
        num_channels = [num_channels[i] * block.expansion for i in range(len(num_channels))]
        self.transition2 = self._make_transition_layer(pre_stage_channels, num_channels)
        self.stage3, pre_stage_channels = self._make_stage(self.stage3_cfg, num_channels)

        self.stage4_cfg = cfg['MODEL']['EXTRA']['STAGE4']
        num_channels = self.stage4_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage4_cfg['BLOCK']]
        num_channels = [num_channels[i] * block.expansion for i in range(len(num_channels))]
        self.transition3 = self._make_transition_layer(pre_stage_channels, num_channels)
        self.stage4, pre_stage_channels = self._make_stage(self.stage4_cfg, num_channels, multi_scale_output=True)

        self.num_deconvs = cfg['MODEL']['EXTRA']['DECONV']['NUM_DECONVS']
        self.deconv_config = cfg['MODEL']['EXTRA']['DECONV']
        self.pretrained_layers = cfg['MODEL']['EXTRA']['PRETRAINED_LAYERS']

        self.deconv_layers = self._make_deconv_layers(cfg, pre_stage_channels[0])
        self.final_layers = self._make_final_layers(cfg, pre_stage_channels)

    def _make_final_layers(self, cfg, channels):
        kernel_size = cfg['MODEL']['EXTRA']['FINAL_CONV_KERNEL']
        layers = []
        for scale in self._out_scales:
            layers.append(nn.Conv2d(in_channels=channels[scale], out_channels=self._frames_out,
                                     kernel_size=kernel_size))
        return nn.ModuleList(layers)

    def _get_deconv_cfg(self, deconv_kernel):
        if deconv_kernel == 4:
            return deconv_kernel, 1, 0
        if deconv_kernel == 3:
            return deconv_kernel, 1, 1
        if deconv_kernel == 2:
            return deconv_kernel, 0, 0

    def _make_deconv_layers(self, cfg, input_channels):
        extra = cfg.MODEL.EXTRA
        deconv_cfg = extra.DECONV
        deconv_layers = []
        for i in range(deconv_cfg.NUM_DECONVS):
            output_channels = input_channels
            deconv_kernel, padding, output_padding = self._get_deconv_cfg(deconv_cfg.KERNEL_SIZE[i])
            layers = [nn.Sequential(
                nn.ConvTranspose2d(input_channels, output_channels, deconv_kernel, stride=2,
                                    padding=padding, output_padding=output_padding, bias=False),
                nn.BatchNorm2d(output_channels, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True))]
            deconv_layers.append(nn.Sequential(*layers))
            input_channels = output_channels
        return nn.ModuleList(deconv_layers)

    def _make_transition_layer(self, num_channels_pre_layer, num_channels_cur_layer):
        num_branches_cur = len(num_channels_cur_layer)
        num_branches_pre = len(num_channels_pre_layer)
        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                    transition_layers.append(nn.Sequential(
                        nn.Conv2d(num_channels_pre_layer[i], num_channels_cur_layer[i], 3, 1, 1, bias=False),
                        nn.BatchNorm2d(num_channels_cur_layer[i], momentum=BN_MOMENTUM),
                        nn.ReLU(inplace=True)))
                else:
                    transition_layers.append(None)
            else:
                conv3x3s = []
                for j in range(i + 1 - num_branches_pre):
                    inchannels = num_channels_pre_layer[-1]
                    outchannels = num_channels_cur_layer[i] if j == i - num_branches_pre else inchannels
                    conv3x3s.append(nn.Sequential(
                        nn.Conv2d(inchannels, outchannels, 3, 2, 1, bias=False),
                        nn.BatchNorm2d(outchannels, momentum=BN_MOMENTUM),
                        nn.ReLU(inplace=True)))
                transition_layers.append(nn.Sequential(*conv3x3s))
        return nn.ModuleList(transition_layers)

    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(inplanes, planes))
        return nn.Sequential(*layers)

    def _make_stage(self, layer_config, num_inchannels, multi_scale_output=True):
        num_modules = layer_config['NUM_MODULES']
        num_branches = layer_config['NUM_BRANCHES']
        num_blocks = layer_config['NUM_BLOCKS']
        num_channels = layer_config['NUM_CHANNELS']
        block = blocks_dict[layer_config['BLOCK']]
        fuse_method = layer_config['FUSE_METHOD']
        modules = []
        for i in range(num_modules):
            reset_multi_scale_output = not (not multi_scale_output and i == num_modules - 1)
            modules.append(HighResolutionModule(num_branches, block, num_blocks, num_inchannels,
                                                 num_channels, fuse_method, reset_multi_scale_output))
            num_inchannels = modules[-1].get_num_inchannels()
        return nn.Sequential(*modules), num_inchannels

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)

        x_list = [self.transition1[i](x) if self.transition1[i] is not None else x
                  for i in range(self.stage2_cfg['NUM_BRANCHES'])]
        y_list = self.stage2(x_list)

        x_list = [self.transition2[i](y_list[-1]) if self.transition2[i] is not None else y_list[i]
                  for i in range(self.stage3_cfg['NUM_BRANCHES'])]
        y_list = self.stage3(x_list)

        x_list = [self.transition3[i](y_list[-1]) if self.transition3[i] is not None else y_list[i]
                  for i in range(self.stage4_cfg['NUM_BRANCHES'])]
        y_list = self.stage4(x_list)

        y_out = {}
        for scale in self._out_scales:
            x = y_list[scale]
            for i in range(self.num_deconvs):
                x = self.deconv_layers[i][scale](x)
            y_out[scale] = self.final_layers[scale](x)
        return y_out


class AttrDict(dict):
    def __init__(self, d=None):
        super().__init__()
        for k, v in (d or {}).items():
            self[k] = AttrDict(v) if isinstance(v, dict) else v

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


def build_model(cfg):
    assert cfg["model"]["name"] == "hrnet"
    return HRNet(AttrDict(cfg["model"]))


# ===========================================================================
# Weights
# ===========================================================================
def _as_loadable_checkpoint(path, out_dir):
    """Kaggle unpacks an uploaded .pth (a zip archive) into a folder.
    If `path` is such a folder, zip it back into a checkpoint torch.load can read."""
    if not osp.isdir(path):
        return path
    import os
    root = next((r for r, _, files in os.walk(path) if "data.pkl" in files), None)
    if root is None:
        raise FileNotFoundError(f"{path} is a folder without data.pkl: not a PyTorch checkpoint")
    name = osp.basename(root.rstrip("/\\")) or "archive"
    name = name[:-4] if name.endswith(".pth") else name
    os.makedirs(out_dir, exist_ok=True)
    out = osp.join(out_dir, f"{name}_repacked.pth")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
        for r, _, files in os.walk(root):
            for f in files:
                full = osp.join(r, f)
                z.write(full, arcname=f"{name}/{osp.relpath(full, root)}")
    return out


def _read_checkpoint(path):
    return torch.load(_as_loadable_checkpoint(path, osp.join(HERE, "weights")),
                      map_location="cpu", weights_only=False)


def load_state_dict_clean(path, ck=None):
    """Raw state_dict, or one wrapped under model_state_dict / state_dict / model.
    Strips the 'module.' prefix that DataParallel adds."""
    ck = _read_checkpoint(path) if ck is None else ck
    sd = ck
    if isinstance(ck, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ck and isinstance(ck[key], dict):
                sd = ck[key]
                break
    elif hasattr(ck, "state_dict"):
        sd = ck.state_dict()
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


def load_model(path=FAST_STEM_CKPT, device="cpu"):
    """Build the architecture the checkpoint was trained with and load it strictly.
    Returns (model, cfg, arch_name, center_offset).

    center_offset (x, y) in heatmap pixels is added to every detected blob centre,
    as the training notebook does when it measures F1. Checkpoints saved before it
    was stored have none, which means (0, 0)."""
    assert osp.exists(path), f"weights not found: {path}"
    ck = _read_checkpoint(path)
    sd = load_state_dict_clean(path, ck)
    fast = any(k.startswith("deconv_layers.") for k in sd)
    cfg = cfg_variant(fast)
    model = build_model(cfg)
    model.load_state_dict(sd)                      # strict: every tensor must match
    off = ck.get("center_offset") if isinstance(ck, dict) else None
    off = (float(off[0]), float(off[1])) if off is not None else (0.0, 0.0)
    return model.to(device).eval(), cfg, ("FAST_STEM" if fast else "original WASB"), off


# ===========================================================================
# Affine warp (verbatim from utils/image.py, Microsoft / Xingyi Zhou, MIT)
# ===========================================================================
def get_dir(src_point, rot_rad):
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    return [src_point[0] * cs - src_point[1] * sn, src_point[0] * sn + src_point[1] * cs]


def get_3rd_point(a, b):
    direct = a - b
    return b + np.array([-direct[1], direct[0]], dtype=np.float32)


def get_affine_transform(center, scale, rot, output_size, shift=np.array([0, 0], dtype=np.float32), inv=0):
    if not isinstance(scale, (np.ndarray, list)):
        scale = np.array([scale, scale], dtype=np.float32)
    src_w = scale[0]
    dst_w, dst_h = output_size[0], output_size[1]
    rot_rad = np.pi * rot / 180
    src_dir = get_dir([0, src_w * -0.5], rot_rad)
    dst_dir = np.array([0, dst_w * -0.5], np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center + scale * shift
    src[1, :] = center + src_dir + scale * shift
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5], np.float32) + dst_dir
    src[2:, :] = get_3rd_point(src[0, :], src[1, :])
    dst[2:, :] = get_3rd_point(dst[0, :], dst[1, :])

    if inv:
        return cv2.getAffineTransform(np.float32(dst), np.float32(src))
    return cv2.getAffineTransform(np.float32(src), np.float32(dst))


def affine_transform(pt, t):
    new_pt = np.array([pt[0], pt[1], 1.], dtype=np.float32).T
    return np.dot(t, new_pt)[:2]


def get_transform(img, input_wh, inv=0):
    h, w = img.shape[:2]
    c = np.array([w / 2., h / 2.], dtype=np.float32)
    s = max(h, w) * 1.0
    return get_affine_transform(c, s, 0, [input_wh[0], input_wh[1]], inv=inv)
