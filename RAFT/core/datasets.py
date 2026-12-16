"""Training datasets for fine-tuning RAFT on Sintel, KITTI and river data, in two modes.

    dense  full frames, loaded lazily and augmented (RAFT's standard training)
    patch  80x80 patches cut around Shi-Tomasi corners of the first frame, together with the
           ground-truth flow and validity mask of the patch (patch-based RAFT)

`fetch_dataloader(args)` builds the loader from `args.stage` ('sintel', 'kitti' or 'River') and
`args.mode` ('dense' or 'patch'). Dataset roots come from the optional `args.sintel_root`,
`args.kitti_root` and `args.river_root`.

Derived from RAFT's core/datasets.py (https://github.com/princeton-vl/RAFT, BSD-3-Clause, see
RAFT/LICENSE), which in turn is based on https://github.com/NVIDIA/flownet2-pytorch.
Changes: dataset lists shared by both modes, patch mode added, FlyingChairs / FlyingThings3D / HD1K
and the test-split code removed.
"""
import os
import os.path as osp
import random
from glob import glob

import cv2
import numpy as np
import torch
import torch.utils.data as data

from utils import frame_utils
from utils.augmentor import FlowAugmentor, SparseFlowAugmentor

SINTEL_ROOT = "datasets/Sintel"
KITTI_ROOT = "datasets/KITTI"
RIVER_ROOT = "datasets/River"

PATCH_HALF = 40  # patches are 80 x 80 px
CORNER_PARAMS = dict(maxCorners=100, qualityLevel=0.01, minDistance=40, blockSize=20)
# Frames whose path contains one of these keys are masked to the polygon before corner detection.
ROI_POLYGONS = {
    "ACS": [[445, 0], [915, 0], [720, 420], [305, 415]],
    "BRJ": [[280, 0], [780, 0], [725, 260], [190, 200]],
}
MAX_FLOW = 1000  # |u|, |v| at or above this are marked invalid (dense ground truth only)


# --------------------------------------------------------------------------- frame and flow lists
def sintel_pairs(root, dstype, split="training"):
    """Consecutive frame pairs and flow files of MPI Sintel (`dstype`: 'clean' or 'final')."""
    image_root, flow_root = osp.join(root, split, dstype), osp.join(root, split, "flow")
    pairs, flows = [], []
    for scene in sorted(os.listdir(image_root)):
        frames = sorted(glob(osp.join(image_root, scene, "*.png")))
        pairs += list(zip(frames[:-1], frames[1:]))
        flows += sorted(glob(osp.join(flow_root, scene, "*.flo")))
    return pairs, flows


def kitti_pairs(root, split="training"):
    root = osp.join(root, split)
    images1 = sorted(glob(osp.join(root, "image_2/*_10.png")))
    images2 = sorted(glob(osp.join(root, "image_2/*_11.png")))
    return list(zip(images1, images2)), sorted(glob(osp.join(root, "flow_occ/*_10.png")))


def river_pairs(root):
    """Expects <root>/images/<river>/*_10.png, *_11.png and <root>/flow/<river>/*_10.flo."""
    image_root, flow_root = osp.join(root, "images"), osp.join(root, "flow")
    pairs, flows = [], []
    for river in sorted(os.listdir(image_root)):
        images1 = sorted(glob(osp.join(image_root, river, "*_10.png")))
        images2 = sorted(glob(osp.join(image_root, river, "*_11.png")))
        pairs += list(zip(images1, images2))
        flows += sorted(glob(osp.join(flow_root, river, "*_10.flo")))
    return pairs, flows


def check_lengths(image_pairs, flow_paths):
    if len(image_pairs) != len(flow_paths):
        raise ValueError(f"{len(image_pairs)} frame pairs but {len(flow_paths)} flow files; "
                         "they must match one-to-one (sorted order).")


def to_rgb(img):
    """Return an (H, W, 3) array; grayscale images are replicated, an alpha channel is dropped."""
    return img[..., :3] if img.ndim == 3 else np.stack([img] * 3, axis=-1)


# --------------------------------------------------------------------------- dense mode
class DenseFlowDataset(data.Dataset):
    """Full frame pairs with ground-truth flow, loaded on access and augmented."""

    def __init__(self, image_pairs, flow_paths, aug_params=None, sparse=False):
        check_lengths(image_pairs, flow_paths)
        self.image_pairs, self.flow_paths, self.sparse = image_pairs, flow_paths, sparse
        self.augmentor = None
        if aug_params is not None:
            self.augmentor = (SparseFlowAugmentor if sparse else FlowAugmentor)(**aug_params)
        self.init_seed = False

    def __getitem__(self, index):
        if not self.init_seed:  # different random augmentations in every worker
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                torch.manual_seed(worker_info.id)
                np.random.seed(worker_info.id)
                random.seed(worker_info.id)
                self.init_seed = True

        valid = None
        if self.sparse:
            flow, valid = frame_utils.readFlowKITTI(self.flow_paths[index])
        else:
            flow = frame_utils.read_gen(self.flow_paths[index])
        flow = np.array(flow).astype(np.float32)
        img1, img2 = (to_rgb(np.array(frame_utils.read_gen(p)).astype(np.uint8)) for p in self.image_pairs[index])

        if self.augmentor is not None:
            if self.sparse:
                img1, img2, flow, valid = self.augmentor(img1, img2, flow, valid)
            else:
                img1, img2, flow = self.augmentor(img1, img2, flow)

        img1 = torch.from_numpy(img1).permute(2, 0, 1).float()
        img2 = torch.from_numpy(img2).permute(2, 0, 1).float()
        flow = torch.from_numpy(flow).permute(2, 0, 1).float()
        if valid is not None:
            valid = torch.from_numpy(valid)
        else:
            valid = (flow[0].abs() < MAX_FLOW) & (flow[1].abs() < MAX_FLOW)
        return img1, img2, flow, valid.float()

    def __len__(self):
        return len(self.image_pairs)


# --------------------------------------------------------------------------- patch mode
def extract_patches(image_pair, flow_path, sparse):
    """Cut patches around corners of the first frame.

    Returns a list of (img1, img2, flow, valid) numpy arrays of shapes (80, 80, 3), (80, 80, 3),
    (80, 80, 2) and (80, 80).
    """
    if sparse:  # KITTI: flow and validity are stored together
        flow, valid = frame_utils.readFlowKITTI(flow_path)
    else:
        flow, valid = frame_utils.read_gen(flow_path), None
    flow = np.array(flow).astype(np.float32)
    img1, img2 = (to_rgb(np.array(frame_utils.read_gen(p)).astype(np.uint8)) for p in image_pair)

    for key, polygon in ROI_POLYGONS.items():
        if key in image_pair[0]:
            mask = np.zeros(img1.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(polygon, np.int32)], 255)
            # NOTE: only the first frame is masked (as in the original code), so patches of frame 1
            # are black outside the polygon while the matching patches of frame 2 are not.
            img1 = cv2.bitwise_and(img1, img1, mask=mask)
            break

    corners = cv2.goodFeaturesToTrack(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), mask=None, **CORNER_PARAMS)
    if corners is None:
        return []

    height, width = img1.shape[:2]
    patches = []
    for x, y in corners.reshape(-1, 2):
        if PATCH_HALF <= x < width - PATCH_HALF and PATCH_HALF <= y < height - PATCH_HALF:
            rows = slice(int(y) - PATCH_HALF, int(y) + PATCH_HALF)
            cols = slice(int(x) - PATCH_HALF, int(x) + PATCH_HALF)
            flo = flow[rows, cols]
            val = valid[rows, cols] if valid is not None else (np.abs(flo[..., 0]) < MAX_FLOW) & (np.abs(flo[..., 1]) < MAX_FLOW)
            # copies, so a patch does not keep its whole source frame alive
            patches.append((img1[rows, cols].copy(), img2[rows, cols].copy(), flo.copy(), val.copy()))
    return patches


class PatchFlowDataset(data.Dataset):
    """All patches of a list of frame pairs; images stay uint8 in memory and become floats on access."""

    def __init__(self, image_pairs, flow_paths, sparse=False):
        check_lengths(image_pairs, flow_paths)
        self.patches = []
        # The original code skipped the very last pair (`range(len(image_list) - 1)`); kept so the
        # dataset stays identical.
        for pair, flow_path in list(zip(image_pairs, flow_paths))[:-1]:
            self.patches += extract_patches(pair, flow_path, sparse)

    def __getitem__(self, index):
        img1, img2, flow, valid = self.patches[index]

        def to_tensor(a):
            return torch.from_numpy(a).permute(2, 0, 1).float()

        return to_tensor(img1), to_tensor(img2), to_tensor(flow), torch.from_numpy(valid).float()

    def __len__(self):
        return len(self.patches)


# --------------------------------------------------------------------------- loader
def build_dataset(args):
    dense = args.mode == "dense"

    def make(pairs_and_flows, aug_params, sparse=False):
        pairs, flows = pairs_and_flows
        return DenseFlowDataset(pairs, flows, aug_params, sparse) if dense else PatchFlowDataset(pairs, flows, sparse)

    def aug(min_scale, max_scale, do_flip):  # only used in dense mode
        return {"crop_size": args.image_size, "min_scale": min_scale, "max_scale": max_scale, "do_flip": do_flip}

    if args.stage == "sintel":
        root = getattr(args, "sintel_root", None) or SINTEL_ROOT
        return data.ConcatDataset([make(sintel_pairs(root, d), aug(-0.2, 0.6, True)) for d in ("clean", "final")])
    if args.stage == "kitti":
        root = getattr(args, "kitti_root", None) or KITTI_ROOT
        return make(kitti_pairs(root), aug(-0.2, 0.4, False), sparse=True)
    if args.stage == "River":
        root = getattr(args, "river_root", None) or RIVER_ROOT
        return make(river_pairs(root), aug(-0.2, 0.6, True))
    raise ValueError(f"Unknown stage {args.stage!r}; expected 'sintel', 'kitti' or 'River'.")


def fetch_dataloader(args):
    """Create the training data loader for `args.stage` and `args.mode`."""
    train_dataset = build_dataset(args)
    train_loader = data.DataLoader(train_dataset, batch_size=args.batch_size, pin_memory=False,
                                   shuffle=True, num_workers=4, drop_last=True)
    print("Training with %d %s (%s mode)" % (len(train_dataset), "patch pairs" if args.mode == "patch" else "image pairs", args.mode))
    return train_loader
