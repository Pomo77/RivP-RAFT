<div align="center">

# RivP-RAFT: A Patch-based RAFT Model for Efficient River Surface Velocity Estimation Using Images

[![Paper](https://img.shields.io/badge/Paper-ScienceDirect-orange)](https://www.sciencedirect.com/science/article/abs/pii/S0955598626000075)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-ee4c2c)](#installation)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Pouria Moradi<sup>1</sup>, Neda Faraji<sup>1</sup>, Masoumeh Hashemi<sup>2</sup>, Javad Ataei<sup>3</sup>

<sub><sup>1</sup> Department of Electrical Engineering, Imam Khomeini International University, Qazvin, Iran<br> <sup>2</sup> Plant, Soil and Climate Department, Utah State University, Logan, UT, USA<br> <sup>3</sup> Qazvin Regional Water Company, Qazvin, Iran</sub>

<img src="images/patch_inference.png" width="70%" alt="RivP-RAFT patch-based inference pipeline">

<sub><i>RivP-RAFT inference: patches are cut only inside a masked region of interest from two consecutive frames, passed through the patch-wise optical-flow model and post-processed into a velocity profile.</i></sub>

</div>

---

Official implementation of the paper [RivP-RAFT](https://www.sciencedirect.com/science/article/abs/pii/S0955598626000075). The method measures river surface velocity and discharge from ordinary video by running a fine-tuned, patch-based version of the [RAFT](https://github.com/princeton-vl/RAFT) optical-flow network only where it is needed: on small patches along a river cross-section. The patches are built around keypoints detected in each frame.

## Highlights
- **Labelled river data without manual labelling.** Optical-flow ground truth is scarce for rivers. We generate image pairs with flow labels from unlabeled river videos using the [RealFlow](https://github.com/megvii-research/RealFlow) technique and use them to fine-tune RAFT.
- **Patch-based training and inference.** RAFT is trained and run on 80 x 80 patches instead of full frames, which makes it fast enough for flood-warning use.
- **Robust post-processing.** Directional filtering, median-based outlier removal and smoothing turn noisy patch flows into a clean cross-section velocity profile and a discharge estimate.
- **Accurate and fast.** On Colorado's Blue River, RivP-RAFT estimates a discharge of **26.8 m³/s with a 1.5 % relative error** and runs at **0.39 frames per second**, versus 0.03 frames per second for dense RAFT.

## Table of contents

1. [Method overview](#method-overview)
2. [Results](#results)
3. [Repository structure](#repository-structure)
4. [Installation](#installation)
5. [Data and pretrained models](#data-and-pretrained-models)
6. [Usage](#usage)
   - [Step 1: generate a labelled river dataset](#step-1-generate-a-labelled-river-dataset)
   - [Step 2: train P-RAFT and fine-tune RivP-RAFT](#step-2-train-p-raft-and-fine-tune-rivp-raft)
   - [Step 3: estimate river velocity and discharge](#step-3-estimate-river-velocity-and-discharge)
7. [Citation](#citation)
8. [Acknowledgements](#acknowledgements)
9. [License](#license)
10. [Contact](#contact)

## Method overview

The framework has three parts: building a labelled river dataset, training the patch-based network, and running it on a cross-section.

**Models used in this repository**

| Name | Description |
|---|---|
| **RAFT** | Pre-trained dense optical-flow network (Teed & Deng). Starting point of everything below. |
| **Riv-RAFT** | Dense RAFT fine-tuned on river data generated with the RealFlow technique. |
| **P-RAFT** | Patch-based RAFT trained on patches of the Sintel dataset. |
| **RivP-RAFT** | P-RAFT fine-tuned on patches of the generated river data (the proposed model). |


### 1. Labelled river data with RealFlow (E-step / M-step)

Original river frames are turned into training pairs with known flow in an EM-style loop. In the E-step a base model estimates flow on the river frames and renders a new frame from it (together with depth, via splatting), giving rendered images and estimated flows. In the M-step the network is fine-tuned on these pairs. The loop can be repeated, with i indexing the iteration.

<details> <summary><b>Show figure</b></summary> <p align="center"> <img src="images/em_finetuning.jpg" width="85%" alt="EM-style fine-tuning with rendered river images"> </p> </details>

### 2. Patch-based training

Training data (Sintel, or the generated river data of iteration i) are reduced to patches around selected points inside a region of interest Q. Using the train branch on Sintel patches gives P-RAFT; using the fine-tune branch on river patches gives RivP-RAFT(i).

<details> <summary><b>Show figure</b></summary> <p align="center"> <img src="images/patch_training.jpg" width="70%" alt="Patch-based training and fine-tuning"> </p> </details>

### 3. Inference

Inference (see the figure at the top) uses a mask of the region of interest **Q**. The **patch-based** model detects keypoints inside the masked region of each frame, cuts a patch around every keypoint from two consecutive frames, and runs the network on the patches alone. The dense baseline computes the flow of the whole frame and then keeps only the masked region. Both end in the same post-processing and produce a velocity profile along the cross-section (distance from the left bank).

Post-processing, shared by both variants:

1. convert flow (pixels/frame) to velocity: `|flow| x frame_rate x scale x surface-to-depth factor`
2. optional direction filter around the main flow direction
3. average the estimates that share the same distance from the bank
4. median-filter outlier removal, then a moving average
5. cubic-spline profile evaluated at the reference stations, error metrics (MAE, MRE, MBE, RMSE, NSE, R²) and optional discharge (trapezoidal rule, zero velocity at the banks)

## Results

Discharge on Colorado's Blue River:

| Method | Relative error |
|---|:---:|
| PIV | 18.5 % |
| STIV | 9.9 % |
| OTV | 8.1 % |
| Dense RAFT | 12.2 % |
| **RivP-RAFT (ours)** | **1.5 %** (26.8 m³/s) |

Speed: **0.39 fps** for RivP-RAFT versus **0.03 fps** for dense RAFT.

Example output on the Blue River below Dillon (BRJ) site: raw estimates, median-filtered (MED) and smoothed (MED+MA) velocity profiles compared with the reference measurements (GT).

<p align="center"> <img src="images/velocity_profile_brj.png" width="45%" alt="Velocity profile at the BRJ site"> </p>

## Repository structure

```
RivP-RAFT/
├── README.md
├── LICENSE
├── requirements.txt
├── train.py                          # P-RAFT training and RivP-RAFT fine-tuning
├── PatchBasedVelocimetry.py          # RivP-RAFT (patch-based) velocimetry
├── DenseVelocimetry.py               # dense baseline
├── DatasetGeneration/
│   ├── DataGeneration.py             # RealFlow-style labelled river data generation
│   └── RealFlow/                     # code adapted from RealFlow
│       ├── DPT/dpt/                  # depth model (DPT)
│       ├── realflow_utils/           # tools.py, video2img.py
│       └── softmax_splatting/        # softsplat.py
├── RAFT/                             # RAFT code
│   ├── alt_cuda_corr/
│   └── core/                         # datasets.py: dense and patch-based Sintel / KITTI / River datasets
├── weights/
│   ├── dense/                        # RAFT weights (raft-things.pth, raft-sintel.pth)
│   └── patchbased/                   # P-RAFT (raft-patchSintel.pth) and RivP-RAFT (raft-RiverI1Q3.pth)
└── images/                           # figures used in this README
```

## Installation

```bash
git clone https://github.com/Pomo77/RivP-RAFT.git
cd RivP-RAFT

conda create -n rivp-raft python=3.10 -y
conda activate rivp-raft
pip install -r requirements.txt
```

Main dependencies: PyTorch, torchvision, OpenCV, NumPy, SciPy, pandas, openpyxl, matplotlib, imageio, tqdm and [permetrics](https://github.com/thieu1995/permetrics). The dataset-generation step additionally needs a CUDA GPU, [CuPy](https://cupy.dev/) (softmax splatting) and `timm` (DPT). The DPT code is already included in `DatasetGeneration/RealFlow/DPT`; only its weights have to be downloaded (see below).


## Data and pretrained models

| Item | Used for | Where to get it |
|---|---|---|
| RAFT weights (`raft-things.pth`, `raft-sintel.pth`) | starting checkpoints, dense baseline | included in `weights/dense/` (originals: [RAFT repository](https://github.com/princeton-vl/RAFT)) |
| **P-RAFT** and **RivP-RAFT** weights (`raft-patchSintel.pth`, `raft-RiverI1Q3.pth`) | patch-based training and inference | included in `weights/patchbased/` |
| DPT weights (`dpt_large-midas-2f21e586.pt`) | depth for dataset generation | [download](https://github.com/intel-isl/DPT/releases/download/1_0/dpt_large-midas-2f21e586.pt) and save as `weights/dpt_large-midas-2f21e586.pt` |
| Sintel | P-RAFT training | [MPI Sintel](http://sintel.is.tue.mpg.de/), place in `datasets/Sintel/` |
| River video: Blue River below Dillon (Colorado) | dataset generation and inference, used in the paper | [USGS ScienceBase](https://www.sciencebase.gov/catalog/item/656609ebd34e3aa43a43f6cb) |
| River data: Tiber and Brenta rivers | dataset generation and inference | [4TU.ResearchData](https://data.4tu.nl/articles/_/12688466/2) |

## Usage

All commands are run from the repository root.

### Step 1: generate a labelled river dataset

`DataGeneration.py` takes an ordered folder of river frames (extract them from a video first, for example with `ffmpeg -i river.mp4 data/frames/site1/%05d.png`). For every pair of consecutive frames it estimates forward and backward flow with RAFT, estimates depth with DPT, and fuses depth-aware forward and backward splatting into a rendered frame. It writes the training triplet *(frame, rendered frame, flow)*.

```bash
python DatasetGeneration/DataGeneration.py \
    --model weights/dense/raft-things.pth \
    --depth_model weights/dpt_large-midas-2f21e586.pt \
    --frames_path data/frames/site1 \
    --save_path datasets/River/images/site1 \
    --iter 32 --alpha 0.75 --splatting softmax \
    --number_of_frames 100
```

Output, in the layout expected by the `River` dataset:

```
datasets/River/
├── images/site1/  <frame>_10.png  <frame>_11.png
└── flow/site1/    <frame>_10.flo
```

Frames are resized to 1024 x 436 by default (`--width`, `--height`). `--alpha` is the time step of the rendered frame; the saved flow is scaled accordingly. `--rotate` rotates frames by 90 degrees. The flow folder is derived from `--save_path` by replacing `images` with `flow` (override with `--flow_save_path`).

To follow the EM-style loop, repeat Step 1 and Step 2: render with the current model, fine-tune on the new data, and use the new checkpoint for the next round. 

### Step 2: train P-RAFT and fine-tune RivP-RAFT

`train.py` trains in two modes, selected with `--mode`:

- `--mode patch`: patch-based training (P-RAFT, RivP-RAFT). Around Shi-Tomasi corners (keypoints) of the first frame (up to 100 per frame, minimum distance 40 px) an **80 x 80** patch pair is cut together with the ground-truth flow and a validity mask. Optional per-site polygons (`ROI_POLYGONS` in `RAFT/core/datasets.py`) restrict the corner search to the river region; edit them for your own site.
- `--mode dense` (default): standard RAFT training on full frames with augmentation (Riv-RAFT).

`--stage` selects the data: `sintel`, `kitti` or `River`. `--corr_levels` sets the number of correlation pyramid levels of RAFT (default: 2 in patch mode, 4 in dense mode); it must match the checkpoint you load.


```bash
# (a) P-RAFT: train on Sintel patches
python train.py --name p-raft --stage sintel --mode patch \
     --batch_size 128 --num_steps 100000 --lr 0.000125 --wdecay 0.00001 --gamma=0.85

# (b) RivP-RAFT: fine-tune P-RAFT on generated river patches
python train.py --name rivp-raft --stage River --mode patch \
    --restore_ckpt weights/patchbased/raft-patchSintel.pth --batch_size 128 --num_steps 70000 --lr 0.000125 --wdecay 0.00001 --gamma=0.85

# (c) Riv-RAFT (dense baseline): fine-tune RAFT on generated river frames
python train.py --name riv-raft --stage River --mode dense \
    --restore_ckpt weights/dense/raft-things.pth --batch_size 5 --image_size 368 768 --num_steps 100000 --lr 0.000125 --wdecay 0.00001 --gamma=0.85
```

Checkpoints and the training curve are written to `checkpoints/` (change with `--output`). The default is two GPUs; use `--gpus 0` for one. Dataset roots default to `datasets/Sintel`, `datasets/KITTI` and `datasets/River` and can be changed with `--sintel_root`, `--kitti_root` and `--river_root`.

### Step 3: estimate river velocity and discharge

The input (`--path`) is either a **folder of frames** or a **video file** (`.mp4`, `.avi`, `.mov`, `.mkv`, ...). `--start` and `--end` select the frames to process (frame numbers starting at 1, `end` exclusive). For a video the frame rate is read from the file unless you pass `--frame_rate`; for a folder it is required.

**The arguments below are those of the Blue River below Dillon (Colorado) site used in the paper.** To run them, first download its video from [USGS ScienceBase](https://www.sciencebase.gov/catalog/item/656609ebd34e3aa43a43f6cb) and save it as `brj.mp4` in the repository root (or change `--path`). `--start 300 --end 500` processes frames 300 to 499.

**Patch-based (RivP-RAFT):**

```bash
python PatchBasedVelocimetry.py \
    --model weights/patchbased/raft-RiverI1Q3.pth \
    --path brj.mp4 --start 300 --end 500 \
    --frame_rate 23.98 --scale 0.008 --surftodepth 0.85 --section_spacing 0.61 \
    --bank "(551.555,452.531)" --roi --roi_params "[[935,447],[3210,735],[3215,815],[910,530]]" \
    --keypoint gftt --maxcorners 200 --mindistance 20 --keypointQality 0.75 \
    --DEVICE cuda \
    --batch_size 2000 \
    --ground_truth "[[3.658,0.014],[4.267,0.226],[4.877,0.384],[5.486,0.723],[6.096,0.971], \
                    [6.706,1.109],[7.315,1.462],[7.925,1.606],[8.534,1.611],[9.144,1.605],  \
                    [9.754,1.812],[10.363,1.757],[10.973,1.854],[11.582,1.889],[12.192,1.775], \
                    [12.802,1.717],[13.411,1.775],[14.021,1.894],[14.630,1.990],[15.240,1.872], \
                    [15.850,1.727],[16.459,1.624],[17.069,1.610],[17.678,1.642],[18.288,1.464], \
                    [18.898,1.339],[19.507,1.148],[20.117,1.073],[20.726,1.108],[21.336,0.924], \
                    [21.946,0.840],[22.555,0.695],[23.165,0.585],[23.774,0.445]]" \
    --depths "[0,0.363,0.801,0.797,0.828,0.851,0.853,0.854,0.967,0.950,0.962,0.992,0.995,1.013,0.994,\
    1.016,1.032,1.047,1.063,1.060,1.089,1.056,1.087,1.104,1.064,1.023,0.941,0.946,0.925,0.873,0.850,0.758,\
    0.818,0.804,0.781,0]"
```

**Dense baseline:**

```bash
python DenseVelocimetry.py \
    --model weights/dense/raft-River.pth \
    --path brj.mp4 --start 300 --end 500 \
    --resizeFactor 0.25 \
    --frame_rate 23.98 --scale 0.008 --surftodepth 0.85 --section_spacing 0.61 \
    --bank "(551.555,452.531)" --roi --roi_params "[[935,447],[3210,735],[3215,815],[910,530]]" \
    --keypoint gftt --maxcorners 200 --mindistance 20 --keypointQality 0.75 \
    --DEVICE cuda \
    --batch_size 10 \
    --ground_truth "[[3.658,0.014],[4.267,0.226],[4.877,0.384],[5.486,0.723],[6.096,0.971], \
                    [6.706,1.109],[7.315,1.462],[7.925,1.606],[8.534,1.611],[9.144,1.605], \
                    [9.754,1.812],[10.363,1.757],[10.973,1.854],[11.582,1.889],[12.192,1.775], \
                    [12.802,1.717],[13.411,1.775],[14.021,1.894],[14.630,1.990],[15.240,1.872], \
                    [15.850,1.727],[16.459,1.624],[17.069,1.610],[17.678,1.642],[18.288,1.464], \
                    [18.898,1.339],[19.507,1.148],[20.117,1.073],[20.726,1.108],[21.336,0.924], \
                    [21.946,0.840],[22.555,0.695],[23.165,0.585],[23.774,0.445]]" \
    --depths "[0,0.363,0.801,0.797,0.828,0.851,0.853,0.854,0.967,0.950,0.962,0.992,0.995,1.013,0.994,\
    1.016,1.032,1.047,1.063,1.060,1.089,1.056,1.087,1.104,1.064,1.023,0.941,0.946,0.925,0.873,0.850,0.758,\
    0.818,0.804,0.781,0]"
```
To process your own river, replace the video, the frame range and the site-specific arguments (`--frame_rate`, `--scale`, `--bank`, `--roi_params`, `--ground_truth`, `--depths`, `--section_spacing`).

<details>
<summary><b>Main arguments</b></summary>

| Argument | Meaning |
|---|---|
| `--model` | RAFT checkpoint (`.pth`) |
| `--path` | folder with the ordered frames, or a video file |
| `--frame_rate` | frame rate (fps); optional for a video (read from the file), required for a folder |
| `--scale` | metres per pixel (of the original frames) |
| `--surftodepth` | factor converting surface velocity to depth-averaged velocity |
| `--bank` | pixel coordinates `(x, y)` of the left-bank reference point; distances are measured from it |
| `--roi_params` | region of interest: rectangle `[x, y, w, h]`, or with `--roi` four polygon corners |
| `--keypoint` | detector: `gftt` (default), `sift`, `orb`, `akaze` |
| `--maxcorners`, `--mindistance` | number and spacing of keypoints |
| `--window_size` | patch size, default `(80, 80)` (patch-based only) |
| `--corr_levels` | correlation pyramid levels of RAFT: 2 for patch-based, 4 for dense models; must match the checkpoint |
| `--resizeFactor` | frame resize factor (dense only) |
| `--phasefilt_params` | `[main flow direction in degrees, tolerance]` direction filter |
| `--ground_truth` | reference measurements `[[distance_m, velocity_m_s], ...]` |
| `--depths`, `--section_spacing` | optional discharge: depth at the banks and at each ground-truth station, and station spacing |
| `--start`, `--end` | frame range for a folder or a video (1-based, `end` exclusive) |
| `--xl_save_path`, `--figure_save_path` | output workbook and figure |
| `--DEVICE`, `--batch_size` | `cpu` / `cuda`, patches (or frame pairs) per forward pass |

Run either script with `--help` for the full list.

</details>

**Outputs**

- `results/velocity_profile.png`: raw, outlier-filtered and smoothed velocity profile with the reference measurements
- `results/metrics.xlsx`: sheet `summary` (MAE, MRE, MBE, RMSE, NSE, R2s) and sheet `per_bin` (the same metrics per distance bin)
- the discharge in the console log when `--depths` and `--section_spacing` are given

## Citation

If you use this code, please cite our paper:

```bibtex
@article{MORADI2026103193,
title = {RivP-RAFT: A patch-based RAFT model for efficient river surface velocity estimation using images},
journal = {Flow Measurement and Instrumentation},
volume = {108},
pages = {103193},
year = {2026},
issn = {0955-5986},
doi = {https://doi.org/10.1016/j.flowmeasinst.2026.103193},
url = {https://www.sciencedirect.com/science/article/pii/S0955598626000075},
author = {Pouria Moradi and Neda Faraji and Masoumeh Hashemi and Javad Ataei},
keywords = {Optical flow, Deep neural networks, Recurrent All-Pairs Field Transforms (RAFT), River surface velocity, Expectation–maximization (EM)},
abstract = {Monitoring river velocity and discharge is crucial for effective water resource management and flood prediction, among which image-based velocimetry techniques stand out for their cost-effectiveness and non-invasive nature. However, image-based methods using deep optical flow neural networks encounter two main challenges. The first challenge is the need for datasets containing flow labels to effectively train the networks, which is not easily obtainable in riverine areas. The second challenge pertains to the need for powerful computational resources, as these networks achieve optical flow estimations at the pixel-level, rendering them unsuitable for real-time flood warning systems. In this paper, we introduce a new framework for measuring river velocity, built on the original architecture of the Recurrent All-pairs Field Transforms (RAFT) network. Our approach improves the performance of the pre-trained RAFT by utilizing a fine-tuning method that incorporates the RealFlow technique for generating labeled data from rivers, followed by well-designed post-processing steps aimed at removing outliers of velocity estimates. We also present an innovative patch-based training framework designed to improve the patch-based RAFT network’s (P-RAFT) efficacy by employing fine-tuning strategy. The fine-tuned patch-based RAFT (RivP-RAFT) provides rapid and accurate river discharge estimation at designated cross-sections of the river, crucial for flood warning applications. On Colorado’s Blue River, it achieved 26.8 m3/s with a relative error 1.5%, significantly outperforming PIV (18.5%), STIV (9.9%), OTV (8.1%), and dense RAFT (12.2%). Moreover, RivP-RAFT operates at 0.39 frames per second, offering a substantial computational advantage over dense RAFT’s 0.03 frames per second.}
}
```
Please also cite RAFT and RealFlow (BibTeX in their repositories).

## Acknowledgements

This work builds on the following open-source projects. We thank the authors for releasing their code.

| Project | Used for | License |
|---|---|---|
| [RAFT](https://github.com/princeton-vl/RAFT) (Teed & Deng, ECCV 2020) | optical-flow model (`RAFT/`), modified dataset loader and training script | BSD-3-Clause |
| [RealFlow](https://github.com/megvii-research/RealFlow) (Han et al., ECCV 2022) | synthetic training-pair generation (adapted, `DatasetGeneration/RealFlow/`) | CC BY-NC-SA 3.0 |
| [DPT](https://github.com/isl-org/DPT) (Ranftl et al., 2021) | depth estimation for dataset generation | MIT |
| [Softmax Splatting](https://github.com/sniklaus/softmax-splatting) (Niklaus & Liu, CVPR 2020) | forward warping for dataset generation | see the repository |

[MPI Sintel](http://sintel.is.tue.mpg.de/) and KITTI are used under their own terms and are not redistributed here. The river videos are available from the sources listed in [Data and pretrained models](#data-and-pretrained-models).

## License

The code in this repository is released under the **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/)** license: you may use, share and adapt it for **non-commercial purposes such as research and education**, with appropriate credit, and adaptations must be shared under the same license. Commercial use requires the written permission of the authors. See [LICENSE](LICENSE).

Third-party components keep their own licenses: `RAFT/` (BSD-3-Clause, see `RAFT/LICENSE`), `DatasetGeneration/RealFlow/` (RealFlow: CC BY-NC-SA 3.0; DPT: MIT; softmax splatting: see its repository).

## Contact

Questions and bug reports: please open an [issue](https://github.com/Pomo77/RivP-RAFT/issues). For other inquiries, contact the corresponding author, Neda Faraji (nfaraji@eng.ikiu.ac.ir).
