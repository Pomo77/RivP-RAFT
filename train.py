"""Train or fine-tune RAFT on full frames (dense) or on patches.

    --mode dense   full frames with augmentation (Riv-RAFT)
    --mode patch   80x80 patches around keypoints (P-RAFT on Sintel, RivP-RAFT on river data)

Examples:
    python train.py --name p-raft --stage sintel --mode patch --restore_ckpt checkpoints/raft-things.pth
    python train.py --name rivp-raft --stage River --mode patch --restore_ckpt checkpoints/p-raft.pth
    python train.py --name riv-raft --stage River --mode dense --restore_ckpt checkpoints/raft-things.pth
"""
from __future__ import print_function, division

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.figure import Figure

sys.path.insert(0,str(Path(__file__).resolve().parent / "RAFT" / "core"))  # RAFT's core/ folder

from raft import RAFT  # noqa: E402
import datasets  # noqa: E402

try:
    from torch.cuda.amp import GradScaler
except ImportError:  # dummy GradScaler for PyTorch < 1.6
    class GradScaler:
        def __init__(self, enabled=False):
            pass

        def scale(self, loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            optimizer.step()

        def update(self):
            pass

MAX_FLOW = 400    # exclude extremely large displacements
SAVE_FREQ = 10000  # save a checkpoint and the training curve every SAVE_FREQ steps


def sequence_loss(flow_preds, flow_gt, valid, gamma=0.8, max_flow=MAX_FLOW):
    """Loss over the sequence of flow predictions (exponentially weighted L1)."""
    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # exclude invalid pixels and extremely large displacements
    mag = torch.sum(flow_gt ** 2, dim=1).sqrt()
    valid = (valid >= 0.5) & (mag < max_flow)
    for i in range(n_predictions):
        i_weight = gamma ** (n_predictions - i - 1)
        i_loss = (flow_preds[i] - flow_gt).abs()
        flow_loss += i_weight * (valid[:, None] * i_loss).mean()

    epe = torch.sum((flow_preds[-1] - flow_gt) ** 2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]
    metrics = {
        "epe": epe.mean().item(),
        "1px": (epe < 1).float().mean().item(),
        "3px": (epe < 3).float().mean().item(),
        "5px": (epe < 5).float().mean().item(),
    }
    return flow_loss, metrics


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fetch_optimizer(args, model):
    """Create the optimizer and the learning-rate scheduler."""
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wdecay, eps=args.epsilon)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, args.lr, args.num_steps + 100,
                                              pct_start=0.05, cycle_momentum=False, anneal_strategy="linear")
    return optimizer, scheduler


class Logger:
    """Running training metrics, printed every `print_freq` steps."""

    def __init__(self, scheduler, args):
        self.scheduler, self.args = scheduler, args
        self.total_steps = 0
        self.running = {}
        self.step_times, self.last_time = [], time.time()
        self.train_epe_list, self.train_steps_list = [], []

    def _print_training_status(self):
        metrics_data = [np.mean(self.running[k]) for k in sorted(self.running)]
        training_str = "[{:6d}, {:10.7f}] ".format(self.total_steps + 1, self.scheduler.get_last_lr()[0])
        metrics_str = ("{:10.4f}, " * len(metrics_data)).format(*metrics_data)

        left = int((self.args.num_steps - (self.total_steps + 1)) * np.mean(self.step_times))
        time_left = "{:02d}h{:02d}m{:02d}s".format(left // 3600, left % 3600 // 60, left % 60)
        print(training_str + metrics_str + f"{time_left:>12}")

        self.train_epe_list.append(np.mean(self.running["epe"]))
        self.train_steps_list.append(self.total_steps)

    def push(self, metrics):
        now = time.time()
        self.step_times.append(now - self.last_time)
        self.last_time = now

        self.total_steps += 1
        for key, value in metrics.items():
            self.running.setdefault(key, []).append(value)

        if self.total_steps % self.args.print_freq == self.args.print_freq - 1:
            self._print_training_status()
            self.running, self.step_times = {}, []


def plot_train(logger, out_dir):
    """Save the running training error (EPE) curve."""
    fig = Figure()
    ax = fig.subplots()
    ax.plot(logger.train_steps_list, logger.train_epe_list)
    ax.set_xlabel("steps")
    ax.set_ylabel("EPE")
    ax.set_title("Running training error (EPE)")
    fig.savefig(out_dir / "train_epe.png", bbox_inches="tight")


def train(args):
    model = nn.DataParallel(RAFT(args), device_ids=args.gpus)
    print("Parameter Count: %d" % count_parameters(model))

    if args.restore_ckpt is not None:
        model.load_state_dict(torch.load(args.restore_ckpt), strict=False)

    model.cuda()
    model.train()
    model.module.freeze_bn()

    train_loader = datasets.fetch_dataloader(args)
    optimizer, scheduler = fetch_optimizer(args, model)
    scaler = GradScaler(enabled=args.mixed_precision)
    logger = Logger(scheduler, args)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = 0
    should_keep_training = True
    while should_keep_training:
        for data_blob in train_loader:
            optimizer.zero_grad()
            image1, image2, flow, valid = [x.cuda() for x in data_blob]

            if args.add_noise:
                stdv = np.random.uniform(0.0, 5.0)
                image1 = (image1 + stdv * torch.randn(*image1.shape).cuda()).clamp(0.0, 255.0)
                image2 = (image2 + stdv * torch.randn(*image2.shape).cuda()).clamp(0.0, 255.0)

            flow_predictions = model(image1, image2, iters=args.iters)
            loss, metrics = sequence_loss(flow_predictions, flow, valid, args.gamma)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)

            scaler.step(optimizer)
            scheduler.step()
            scaler.update()

            logger.push(metrics)

            if total_steps % SAVE_FREQ == SAVE_FREQ - 1:
                torch.save(model.state_dict(), out_dir / f"{total_steps + 1}_{args.name}.pth")
                plot_train(logger, out_dir)

            total_steps += 1
            if total_steps > args.num_steps:
                should_keep_training = False
                break

    final_path = out_dir / f"{args.name}.pth"
    torch.save(model.state_dict(), final_path)
    return final_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="raft", help="name of the experiment (used for checkpoint names)")
    parser.add_argument("--stage", required=True, choices=["sintel", "kitti", "River"], help="dataset to train on")
    parser.add_argument("--mode", default="dense", choices=["dense", "patch"],
                        help="train on full frames (dense) or on 80x80 patches (patch)")
    parser.add_argument("--corr_levels", type=int, default=None,
                    help="correlation pyramid levels (default: 2 for --mode patch, 4 for --mode dense)")
    parser.add_argument("--restore_ckpt", help="checkpoint to start from")
    parser.add_argument("--small", action="store_true", help="use the small model")

    parser.add_argument("--lr", type=float, default=0.00002)
    parser.add_argument("--num_steps", type=int, default=100000)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--image_size", type=int, nargs="+", default=[384, 512],
                        help="crop size of the augmentation (dense mode only)")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1], help="GPU ids, e.g. --gpus 0 for one GPU")
    parser.add_argument("--mixed_precision", action="store_true", help="use mixed precision")

    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--wdecay", type=float, default=0.00005)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.8, help="exponential weighting")
    parser.add_argument("--add_noise", action="store_true", help="add Gaussian noise to the input images")
    parser.add_argument("--print_freq", type=int, default=100, help="printing frequency (steps)")

    parser.add_argument("--output", default="checkpoints", help="folder for checkpoints and the training curve")
    parser.add_argument("--sintel_root", help="MPI Sintel folder (default: datasets/Sintel)")
    parser.add_argument("--kitti_root", help="KITTI folder (default: datasets/KITTI)")
    parser.add_argument("--river_root", help="river dataset folder (default: datasets/River)")
    args = parser.parse_args(argv)
    if args.corr_levels is None:                      
        args.corr_levels = 2 if args.mode == "patch" else 4
    return args


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(1234)
    np.random.seed(1234)
    train(args)
