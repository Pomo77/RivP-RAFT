"""Generate synthetic optical-flow training triplets from river frames (RealFlow-style).

For every pair of consecutive frames (I1, I2):
  1. RAFT estimates the forward and backward flow.
  2. The flows are scaled by alpha (forward) and 1 - alpha (backward), i.e. an intermediate time step.
  3. DPT estimates depth, which is used to decide which pixel wins when pixels collide during splatting.
  4. I1 is splatted forward and I2 backward; an occlusion mask fuses the two into a new frame I2'.
Saved per pair: <name>_10.png (I1), <name>_11.png (I2') in the image folder and <name>_10.flo
(alpha * forward flow) in the flow folder. This is the layout expected by the `River` dataset.

Needs a CUDA GPU. Expected layout: RAFT/ and DPT/ in the repository root and the RealFlow files in
DatasetGeneration/RealFlow/ (softmax_splatting/, realflow_utils/), e.g.:
    python DatasetGeneration/DataGeneration.py --model raft.pth --frames_path frames/ --save_path data/images/site1/ \
        --iter 32 --alpha 0.75 --splatting softmax
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.utils import save_image
from tqdm import tqdm

try:
    import imageio.v2 as imageio
except ImportError:  # older imageio
    import imageio

ROOT = Path(__file__).resolve().parents[1]  # repository root
# RAFT/core first: its modules import each other as top-level modules (`from update import ...`).
sys.path[:0] = [str(ROOT / "RAFT" / "core"), str(ROOT / "DatasetGeneration" / "RealFlow"), str(ROOT)]

from raft import RAFT  # noqa: E402
from utils.frame_utils import writeFlow  # noqa: E402
from utils.utils import InputPadder  # noqa: E402
from realflow_utils.tools import FlowReversal  # noqa: E402
from softmax_splatting import softsplat  # noqa: E402
from DPT.dpt.models import DPTDepthModel  # noqa: E402

IMAGE_EXTS = (".png", ".jpg", ".tif", ".gif", ".pgm", ".bmp", ".jpeg")
DEFAULT_DEPTH_MODEL = str(ROOT / "DPT" / "model" / "dpt_large-midas-2f21e586.pt")


# --------------------------------------------------------------------------- input
def list_frames(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))
    return [os.path.join(folder, f) for f in names]


def load_frame(path, size, rotate):
    """Read a frame as an RGB uint8 array resized to `size` = (width, height)."""
    img = imageio.imread(path).astype("uint8")
    if img.ndim == 2:  # grayscale -> 3 channels
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]  # drop an alpha channel
    if rotate:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(img, size)


def to_tensor(frame):
    return torch.from_numpy(frame).cuda().unsqueeze(0).permute(0, 3, 1, 2).float()


# --------------------------------------------------------------------------- models
def load_raft(args):
    model = torch.nn.DataParallel(RAFT(args))
    model.load_state_dict(torch.load(args.model))
    return model.module.cuda().eval()


def load_depth_model(path):
    model = DPTDepthModel(path=path, backbone="vitl16_384", non_negative=True, enable_attention_hooks=False)
    return model.cuda().eval()


# --------------------------------------------------------------------------- generation
def occlusion_mask(image1, flow_fw):
    """Mask that is 1 where frame 1 (after moving by flow_fw) is visible; dilated by a 5x5 box."""
    _, occ = FlowReversal().forward(image1, flow_fw)
    occ = torch.clamp(occ, 0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate((1 - occ) * 255, kernel) / 255
    return 1 - torch.from_numpy(dilated).permute(2, 0, 1).unsqueeze(0).cuda()


def depth_splat(depth_model, image, flow, splatting):
    """Splat `image` along `flow`, using normalised DPT depth to resolve collisions."""
    depth = depth_model(image.cuda())
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    return softsplat.FunctionSoftsplat(tenInput=image, tenFlow=flow, tenMetric=depth.unsqueeze(0), strType=splatting)


@torch.no_grad()
def generate_pair(flow_net, depth_model, frame1, frame2, alpha, splatting, iters):
    """Return (image1, synthetic image2, flow) for one frame pair.

    Images are (1, 3, H, W) tensors in [0, 1]; the flow is an (H, W, 2) numpy array equal to
    alpha * the forward flow from image1 to the synthetic image2.
    """
    image1, image2 = to_tensor(frame1), to_tensor(frame2)

    # bidirectional flow. NOTE: `8` is the second positional argument of the RealFlow InputPadder
    # (kept verbatim from the original script).
    padder = InputPadder(image1.shape, 8)
    image1, image2 = padder.pad(image1, image2)
    _, flow_forward = flow_net(image1, image2, iters=iters, test_mode=True)
    _, flow_back = flow_net(image2, image1, iters=iters, test_mode=True)
    flow_fw = padder.unpad(flow_forward) * alpha
    flow_bw = padder.unpad(flow_back) * (1 - alpha)
    image1 = padder.unpad(image1).contiguous()
    image2 = padder.unpad(image2)

    occ = occlusion_mask(image1, flow_fw)

    # depth-aware splatting in both directions at a size divisible by 32
    padder = InputPadder(image1.shape, mode="sintel", divisible=32)
    image1, image2, flow_fw, flow_bw = padder.pad(image1 / 255, image2 / 255, flow_fw, flow_bw)
    output1 = depth_splat(depth_model, image1, flow_fw, splatting)
    output2 = depth_splat(depth_model, image2, flow_bw, splatting)

    output = padder.unpad(output1) * occ + (1 - occ) * padder.unpad(output2)
    flow = padder.unpad(flow_fw).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return padder.unpad(image1), output, flow


# --------------------------------------------------------------------------- output
def default_flow_dir(image_dir):
    """Same folder with its last `images` component replaced by `flow` (.../images/site -> .../flow/site)."""
    parts = list(Path(image_dir).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "flow"
            return Path(*parts)
    raise SystemExit("--save_path has no 'images' folder to derive the flow folder from; pass --flow_save_path.")


def save_triplet(image_dir, flow_dir, name, image1, image2, flow):
    save_image(image1, str(image_dir / f"{name}_10.png"))
    save_image(image2, str(image_dir / f"{name}_11.png"))
    writeFlow(str(flow_dir / f"{name}_10.flo"), flow)


# --------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--model", required=True, help="RAFT checkpoint (.pth)")
    p.add_argument("--small", action="store_true", help="use the small RAFT model")
    p.add_argument("--mixed_precision", action="store_true", help="use mixed precision")
    p.add_argument("--frames_path", required=True, help="folder with the ordered input frames")
    p.add_argument("--save_path", required=True, help="output folder for the images (.../images/<site>)")
    p.add_argument("--flow_save_path", help="output folder for the flows (default: save_path with images -> flow)")
    p.add_argument("--depth_model", default=DEFAULT_DEPTH_MODEL, help="DPT checkpoint")
    p.add_argument("--iter", type=int, default=24, help="RAFT iterations (KITTI 24, Sintel 32)")
    p.add_argument("--alpha", type=float, default=0.75, help="time step of the synthetic frame, in (0, 1)")
    p.add_argument("--splatting", default="softmax", help="splatting type passed to softsplat")
    p.add_argument("--number_of_frames", type=int, default=100, help="maximum number of frame pairs to create")
    p.add_argument("--rotate", action="store_true", help="rotate frames by 90 degrees clockwise")
    p.add_argument("--width", type=int, default=1024, help="frames are resized to this width ...")
    p.add_argument("--height", type=int, default=436, help="... and this height")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (RAFT inference and softmax splatting run on the GPU).")

    image_dir = Path(args.save_path)
    flow_dir = Path(args.flow_save_path) if args.flow_save_path else default_flow_dir(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    flow_dir.mkdir(parents=True, exist_ok=True)

    frames = list_frames(args.frames_path)
    pairs = list(zip(frames[:-1], frames[1:]))[:args.number_of_frames]
    if not pairs:
        raise SystemExit(f"Need at least two frames in {args.frames_path}.")

    flow_net, depth_model = load_raft(args), load_depth_model(args.depth_model)
    size = (args.width, args.height)
    frame1 = None
    for path1, path2 in tqdm(pairs, desc="frame pairs"):
        frame1 = load_frame(path1, size, args.rotate) if frame1 is None else frame1  # reuse the previous frame 2
        frame2 = load_frame(path2, size, args.rotate)
        image1, image2, flow = generate_pair(flow_net, depth_model, frame1, frame2, args.alpha, args.splatting, args.iter)
        save_triplet(image_dir, flow_dir, Path(path1).stem, image1, image2, flow)
        frame1 = frame2


if __name__ == "__main__":
    main()
