"""Patch-based river surface velocimetry with RAFT (RivP-RAFT).

Pipeline: river frames -> keypoints -> patch pairs -> RAFT optical flow -> velocity per patch
-> phase filter -> average per distance -> median outlier removal -> moving average
-> comparison with ground truth (figure + Excel metrics).

The input (--path) is either a folder of frames or a video file; --start / --end select the frames to use.

RAFT is imported from the RAFT/core folder next to this script, so it can be run from anywhere, e.g.:
    python PatchBasedVelocimetry.py --model rivp.pth --path frames/ --frame_rate 25 \
        --scale 0.01 --surftodepth 0.85 --bank "(100, 500)" --maxcorners 500 --mindistance 20 \
        --roi_params "[200, 300, 1200, 400]" --ground_truth "[[1, 0.4], [2, 0.6], [3, 0.7]]"
A video works the same way (the frame rate is then read from the file unless --frame_rate is given):
    python PatchBasedVelocimetry.py --path river.mp4 --start 1 --end 301 ...
"""
import argparse
import ast
import logging
import os
import sys
import time
from collections import defaultdict
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from matplotlib.image import imread
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import CubicSpline
from scipy.signal import medfilt
from torch.utils.data import DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parent / "RAFT" / "core"))  # RAFT's core/ folder

log = logging.getLogger("rivp_raft")

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv", ".webm")
BLOCK_SIZE = 20        # block size of goodFeaturesToTrack
RAFT_ITERS = 20        # RAFT refinement iterations
CENTER_HALF = 5        # half-size (px) of the central patch region that is averaged
MEDIAN_WINDOW = 5      # median filter window for outlier removal (odd)
MA_WINDOW = 7          # moving-average window
BIN_WIDTH = 1.0        # distance bin width (m) for per-bin errors


# --------------------------------------------------------------------------- frames
def is_video(path):
    return os.path.isfile(path) and path.lower().endswith(VIDEO_EXTS)


def video_fps(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def read_frames(path, start=None, end=None):
    """Yield the frames of an image folder or a video file one by one as RGB arrays.

    `start` and `end` select a range of frames: 1-based, `end` exclusive, default is all frames.
    """
    first = max((start or 1) - 1, 0)
    last = None if end is None else end - 1
    if is_video(path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"Cannot open the video {path}")
        try:
            for _ in range(first):  # skip by decoding: seeking is not frame-accurate for every codec
                if not cap.grab():
                    return
            count = first
            while last is None or count < last:
                ok, frame = cap.read()
                if not ok:
                    break
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                count += 1
        finally:
            cap.release()
    else:
        files = sorted(p for p in glob(os.path.join(path, "*.*")) if p.lower().endswith(IMAGE_EXTS))
        for file in files[first:last]:
            yield imread(file)


def pairwise(frames):
    """Yield every frame together with its successor: (f1, f2), (f2, f3), ..."""
    previous = None
    for frame in frames:
        if previous is not None:
            yield previous, frame
        previous = frame


# --------------------------------------------------------------------------- patches
def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img[..., :3]


def apply_roi(gray, polygon, roi_params):
    """Restrict `gray` to the ROI; also return the (x, y) offset to add to keypoints."""
    if not roi_params:
        return gray, (0, 0)
    if polygon:  # four [x, y] corners
        mask = np.zeros(gray.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(roi_params[:4], np.int32)], 255)
        return cv2.bitwise_and(gray, gray, mask=mask), (0, 0)
    x, y, w, h = roi_params  # rectangle
    return gray[int(y):int(y + h), int(x):int(x + w)], (x, y)


def detect_keypoints(gray, args):
    """Return keypoints as an (N, 2) array of (x, y) pixel coordinates."""
    if args.keypoint == "gftt":
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=args.maxcorners, qualityLevel=args.keypointQality,
                                      minDistance=args.mindistance, blockSize=BLOCK_SIZE)
        return np.empty((0, 2)) if pts is None else pts.reshape(-1, 2)
    detectors = {"sift": lambda: cv2.SIFT_create(args.maxcorners),
                 "orb": lambda: cv2.ORB_create(args.maxcorners),
                 "akaze": lambda: cv2.AKAZE_create(threshold=0.01)}
    kps = detectors[args.keypoint]().detect(gray, None)
    return np.array([kp.pt for kp in kps], dtype=np.float64).reshape(-1, 2)


class PatchDataset(Dataset):
    """Patch pairs around keypoints of consecutive frames, sorted by distance from the left bank.

    `self.distances` holds the distance (m) of every patch from the bank point, ascending.
    """

    def __init__(self, args):
        half_h, half_w = args.window_size[0] // 2, args.window_size[1] // 2
        patches, dists = [], []

        def add_patches(img1, img2):
            if args.crop_params:
                x, y, w, h = args.crop_params
                window = (slice(int(y), int(y + h)), slice(int(x), int(x + w)))
                img1, img2 = img1[window], img2[window]
            img1, img2 = to_rgb(img1), to_rgb(img2)
            # BGR2GRAY on an RGB image is kept from the original experiments.
            gray, (off_x, off_y) = apply_roi(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), args.roi, args.roi_params)
            height, width = img1.shape[:2]
            for x, y in detect_keypoints(gray, args):
                x, y = x + off_x, y + off_y
                if half_w <= x < width - half_w and half_h <= y < height - half_h:
                    row, col = int(y), int(x)
                    win = (slice(row - half_h, row + half_h), slice(col - half_w, col + half_w))
                    patches.append((img1[win].copy(), img2[win].copy()))  # copy: do not keep whole frames alive
                    dists.append(float(np.sqrt((x - args.bank[0]) ** 2 + (y - args.bank[1]) ** 2) * args.scale))

        n_pairs, waiting = 0, None
        for pair in pairwise(read_frames(args.path, args.start, args.end)):
            if waiting is not None:  # the last pair is skipped, as in the original script
                add_patches(*waiting)
                n_pairs += 1
            waiting = pair

        order = np.argsort(dists, kind="stable")
        self.patches = [patches[i] for i in order]
        self.distances = np.asarray(dists, dtype=float)[order]
        log.info("%d patch pairs from %d frame pairs", len(self.patches), n_pairs)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, i):
        return tuple(torch.from_numpy(p).permute(2, 0, 1).float() for p in self.patches[i])


# --------------------------------------------------------------------------- RAFT
def load_raft(args):
    from raft import RAFT  # available because ./core is on sys.path
    model = torch.nn.DataParallel(RAFT(args))  # checkpoints store keys prefixed with "module."
    model.load_state_dict(torch.load(args.model, map_location=torch.device(args.DEVICE)))
    return model.module.to(args.DEVICE).eval()


def center(t, half=CENTER_HALF):
    """Crop a (B, H, W) tensor to the central (2*half, 2*half) region."""
    cy, cx = t.shape[-2] // 2, t.shape[-1] // 2
    return t[:, cy - half:cy + half, cx - half:cx + half]


@torch.no_grad()
def estimate_flow(model, dataset, args):
    """Return per-patch velocity (m/s) and flow direction (degrees in [0, 360))."""
    from utils.utils import InputPadder  # RAFT helper
    velocity, phase = [], []
    for image1, image2 in DataLoader(dataset, batch_size=args.batch_size):
        image1, image2 = image1.to(args.DEVICE), image2.to(args.DEVICE)
        padder = InputPadder(image1.shape)
        image1, image2 = padder.pad(image1, image2)
        _, flow_up = model(image1, image2, iters=RAFT_ITERS, test_mode=True)
        flow = padder.unpad(flow_up).cpu()
        angle = torch.atan2(flow[:, 1], flow[:, 0]) * 180 / np.pi
        speed = torch.sqrt((flow ** 2).sum(dim=1)) * args.frame_rate * args.scale * args.surftodepth
        velocity += center(speed).mean(dim=(1, 2)).tolist()
        phase += center(angle).mean(dim=(1, 2)).tolist()
    phase = np.asarray(phase, dtype=float)
    return np.asarray(velocity, dtype=float), np.where(phase < 0, phase + 360, phase)


# --------------------------------------------------------------------------- profile
def phase_filter(velocity, phase, distance, main_angle, tolerance):
    """Keep patches whose direction is strictly within main_angle +/- tolerance (no 0/360 wrap-around)."""
    keep = (phase > main_angle - tolerance) & (phase < main_angle + tolerance)
    return velocity[keep], distance[keep]


def average_by_distance(distance, velocity):
    """Average the velocities of patches that share exactly the same distance."""
    groups = defaultdict(list)
    for d, v in zip(distance, velocity):
        groups[float(d)].append(float(v))
    return np.array(list(groups)), np.array([sum(v) / len(v) for v in groups.values()])


def remove_outliers(values, window=MEDIAN_WINDOW):
    """Replace points whose residual to the running median is >= 2x the median absolute residual."""
    smooth = medfilt(values, kernel_size=window)
    resid = values - smooth
    return np.where(np.abs(resid) < 2 * np.median(np.abs(resid)), values, smooth)


def moving_average(x, y, window=MA_WINDOW):
    if len(x) < window:
        raise ValueError(f"Need at least {window} profile points for the moving average, got {len(x)}.")
    return sliding_window_view(x, window).mean(axis=1), sliding_window_view(y, window).mean(axis=1)


# --------------------------------------------------------------------------- evaluation
def metrics(est, gt):
    """MAE, MRE (%), MBE, RMSE, NSE. Errors are gt - estimate (positive bias = estimate too low)."""
    err = gt - est
    with np.errstate(divide="ignore", invalid="ignore"):  # one-point bins are degenerate
        return {"MAE": np.mean(np.abs(err)), "MRE (%)": np.mean(np.abs(err) / gt) * 100,
                "MBE": np.mean(err), "RMSE": np.sqrt(np.mean(err ** 2)),
                "NSE": 1 - np.sum(err ** 2) / np.sum((gt - gt.mean()) ** 2)}


def align_to_ground_truth(x, y, ground_truth):
    """Evaluate the profile (cubic spline) at the ground-truth stations it covers."""
    gt = ground_truth[np.argsort(ground_truth[:, 0], kind="stable")]
    inside = (gt[:, 0] >= x[0]) & (gt[:, 0] <= x[-1])
    return CubicSpline(x, y)(gt[inside, 0]), gt[inside, 1], gt[inside, 0]


def binned_metrics(est, stations, gt, width=BIN_WIDTH):
    """Metrics per bin of `width` metres. As in the original script, the last open bin is dropped."""
    rows, current, start = [], [], stations[0]
    for i, s in enumerate(stations):
        if s <= start + width:
            current.append(i)
        else:
            rows.append(metrics(est[current], gt[current]))
            start, current = s, [i]
    return pd.DataFrame(rows)


def estimate_discharge(positions, velocity, stations, depths, spacing):
    """Trapezoidal discharge across the section.

    `stations` are the distances (m) of ALL measurement verticals, also those outside the range of the
    estimated profile; at each of them the velocity of the nearest profile point (`positions`, `velocity`)
    is used. `depths` = [0 (left bank), one depth per station, 0 (right bank)]; the velocity is 0 at the banks.
    """
    positions, velocity = np.asarray(positions, dtype=float), np.asarray(velocity, dtype=float)
    nearest = [int(np.argmin(np.abs(positions - s))) for s in stations]
    v = np.concatenate(([0.0], velocity[nearest], [0.0]))
    d = np.asarray(depths, dtype=float)
    if len(d) != len(v):
        raise ValueError(f"depths needs one value per ground-truth station plus the two banks "
                         f"({len(v)} values for {len(stations)} stations), got {len(d)}.")
    return float(np.sum((d[:-1] + d[1:]) / 2 * (v[:-1] + v[1:]) / 2 * spacing))


# --------------------------------------------------------------------------- outputs
def ensure_dir(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path


def save_figure(args, raw, med, at_stations=None, ground_truth=None):
    fig = Figure()
    ax = fig.subplots()
    ax.plot(*raw, label="Raw")
    ax.plot(*med, label="MED")
    if at_stations is not None:
        ax.plot(*at_stations, label="MED+MA")
    if ground_truth is not None:
        ax.scatter(ground_truth[:, 0], ground_truth[:, 1], c="red", label="GT")
    ax.set_title(args.plot_title)
    ax.set_xlabel("Distance from left bank (m)")
    ax.set_ylabel("Velocity (m/s)")
    ax.legend()
    fig.savefig(ensure_dir(args.figure_save_path))


def save_excel(path, overall, per_bin):
    try:
        with pd.ExcelWriter(ensure_dir(path)) as writer:
            pd.DataFrame({"metric": list(overall), "value": list(overall.values())}).to_excel(
                writer, sheet_name="summary", index=False)
            per_bin.rename_axis("bin").reset_index().assign(bin=lambda d: d["bin"] + 1).to_excel(
                writer, sheet_name="per_bin", index=False)
    except OSError as exc:  # e.g. the file is open in Excel; keep the rest of the run
        log.error("Could not write %s: %s", path, exc)


# --------------------------------------------------------------------------- main
def run(args):
    model = load_raft(args)
    dataset = PatchDataset(args)
    if len(dataset) == 0:
        sys.exit("No keypoint patches were extracted; check the images, ROI and keypoint settings.")

    start = time.perf_counter()
    velocity, phase = estimate_flow(model, dataset, args)
    distance = dataset.distances
    if args.phasefilt_params:
        velocity, distance = phase_filter(velocity, phase, distance, *args.phasefilt_params)

    x, raw = average_by_distance(distance, velocity)
    med = remove_outliers(raw)
    x_ma, y_ma = moving_average(x, med)
    elapsed = time.perf_counter() - start
    log.info("Mean velocity  RAW: %.4f  MED: %.4f  MED+MA: %.4f m/s", raw.mean(), med.mean(), y_ma.mean())

    gt = np.asarray(args.ground_truth, dtype=float) if args.ground_truth else None
    at_stations = None
    if gt is not None and len(gt) > 1:
        est, gt_v, stations = align_to_ground_truth(x_ma, y_ma, gt)
        at_stations = (stations, est)
        from permetrics.regression import RegressionMetric
        overall = {**metrics(est, gt_v), "R2": RegressionMetric(gt_v, est).R2()}
        log.info("Metrics: " + "  ".join(f"{k}={v:.4f}" for k, v in overall.items()))
        save_excel(args.xl_save_path, overall, binned_metrics(est, stations, gt_v))
        if args.depths and args.section_spacing:
            log.info("Discharge: %.4f m^3/s", estimate_discharge(
                stations, est, gt[:, 0], args.depths, args.section_spacing))

    save_figure(args, (x, raw), (x, med), at_stations, gt)
    log.info("Processing time: %.2f s", elapsed)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    lit = ast.literal_eval  # safe replacement for the original `type=eval`
    p.add_argument("--model", required=True, help="RAFT checkpoint (.pth)")
    p.add_argument("--path", required=True, help="folder with the ordered river frames, or a video file")
    p.add_argument("--corr_levels", default=2, help="correlation pyramid levels in raft(2 for patch-based and 4 for dense)")
    p.add_argument("--DEVICE", default="cpu", help="cpu or cuda")
    p.add_argument("--small", action="store_true", help="use the small RAFT model")
    p.add_argument("--mixed_precision", action="store_true", help="use mixed precision")
    p.add_argument("--alternate_corr", action="store_true", help="use the memory-efficient correlation")
    p.add_argument("--batch_size", type=int, default=16, help="patch pairs per forward pass")
    p.add_argument("--frame_rate", type=float, help="frame rate (fps); read from the file for a video, required for a folder")
    p.add_argument("--scale", type=float, required=True, help="metres per pixel")
    p.add_argument("--surftodepth", type=float, required=True, help="surface -> depth-averaged velocity factor")
    p.add_argument("--window_size", type=lit, default=(80, 80), help="patch size (height, width) in px")
    p.add_argument("--bank", type=lit, required=True, help="pixel coordinates (x, y) of the left bank")
    p.add_argument("--start", type=int, help="first frame to use (1-based; frame number in a video)")
    p.add_argument("--end", type=int, help="frame at which to stop (1-based, exclusive)")
    p.add_argument("--crop_params", type=lit, help="crop of every frame: [x, y, width, height]")
    p.add_argument("--roi", action="store_true", help="roi_params is a polygon instead of a rectangle")
    p.add_argument("--roi_params", type=lit, help="rectangle [x, y, width, height] or, with --roi, four [x, y] "
                   "corners (upper-left, upper-right, lower-right, lower-left)")
    p.add_argument("--keypoint", default="gftt", choices=["gftt", "sift", "orb", "akaze"])
    p.add_argument("--maxcorners", type=int, required=True, help="max keypoints per frame")
    p.add_argument("--mindistance", type=int, help="min distance between keypoints (gftt)")
    p.add_argument("--keypointQality", type=float, default=0.01, help="keypoint quality level (gftt)")
    p.add_argument("--phasefilt_params", type=lit, help="[main flow direction (deg, 0-360), allowed deviation]")
    p.add_argument("--ground_truth", type=lit, help="[[distance_m, velocity_m_s], ...]")
    p.add_argument("--depths", type=lit, help="optional discharge: [0, depth per ground-truth station, 0]")
    p.add_argument("--section_spacing", type=float, help="optional discharge: spacing (m) between stations")
    p.add_argument("--xl_save_path", default="results/metrics.xlsx")
    p.add_argument("--figure_save_path", default="results/velocity_profile.png")
    p.add_argument("--plot_title", default="Surface velocity profile")
    args = p.parse_args(argv)
    if args.keypoint == "gftt" and args.mindistance is None:
        p.error("--mindistance is required for the gftt detector")
    if args.roi and not args.roi_params:
        p.error("--roi requires --roi_params")
    if not os.path.exists(args.path):
        p.error(f"--path {args.path} does not exist")
    if args.frame_rate is None:
        if not is_video(args.path):
            p.error("--frame_rate is required when --path is a folder of frames")
        args.frame_rate = video_fps(args.path)
        if not args.frame_rate > 0:
            p.error("could not read the frame rate of the video; pass --frame_rate")
        log.info("Using the frame rate of the video: %g fps", args.frame_rate)
    return args


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    run(parse_args())

