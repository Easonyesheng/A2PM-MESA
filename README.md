<div align="center">
  <img src="assets/mesa-ava.png" height="90" alt="MESA logo">
  <h1>A2PM: Area to Point Matching</h1>
  <p><b>Match areas first, then points.</b><br>
  A training-free, plug-and-play framework that boosts any point matcher on high-resolution images and large viewpoint or scale changes.</p>

  <p>
    <a href="https://easonyesheng.github.io/A2PM-MESA/"><img src="https://img.shields.io/badge/Project-Page-2563eb?style=flat-square" alt="Project Page"></a>
    <a href="https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_MESA_Matching_Everything_by_Segmenting_Anything_CVPR_2024_paper.html"><img src="https://img.shields.io/badge/CVPR'24-MESA-7c3aed?style=flat-square" alt="MESA CVPR 2024"></a>
    <a href="https://ieeexplore.ieee.org/document/11300989/"><img src="https://img.shields.io/badge/TPAMI'26-DMESA-1d4ed8?style=flat-square" alt="DMESA TPAMI"></a>
    <a href="https://doi.org/10.1016/j.patcog.2026.113920"><img src="https://img.shields.io/badge/PR'26-SGAM-0ea5e9?style=flat-square" alt="SGAM PR"></a>
    <a href="https://arxiv.org/abs/2408.00279"><img src="https://img.shields.io/badge/arXiv-2408.00279-b31b1b?style=flat-square" alt="arXiv"></a>
    <a href="https://www.bilibili.com/video/BV19BsFe5E6U/"><img src="https://img.shields.io/badge/Bilibili-Video-ff69b4?style=flat-square" alt="Video"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"></a>
  </p>
</div>

![A2PM](assets/A2PM.png)

<p align="center"><i>Resizing the whole image (top) distorts it and loses local detail. A2PM (bottom) first matches <b>areas</b>, runs the point matcher (PM) on each cropped pair, and fuses the results.</i></p>

This repository is the official, [Hydra](https://github.com/facebookresearch/hydra)-based implementation of the **A2PM** family:

| Method | Venue | Area matching | Links |
|:--|:--|:--|:--|
| **SGAM** | Pattern Recognition 2026 | Semantic prior + geometric consistency | [paper](https://doi.org/10.1016/j.patcog.2026.113920) · [arXiv](https://arxiv.org/abs/2305.00194) · [early code](https://github.com/Easonyesheng/SGAM) |
| **MESA** | CVPR 2024 | SAM area graph + graph-cut energy minimization (this repo ships a **training-free** variant, `MESA-free`) | [paper](https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_MESA_Matching_Everything_by_Segmenting_Anything_CVPR_2024_paper.html) · [project](https://cvl.sjtu.edu.cn/getpaper/1103) |
| **DMESA** | TPAMI 2026 | Dense area-matching distributions (GMM + EM), ~5× faster than MESA | [paper](https://ieeexplore.ieee.org/document/11300989/) · [arXiv](https://arxiv.org/abs/2408.00279) · [project](https://cvl.sjtu.edu.cn/getpaper/1107) |

**Highlights**
- 🔌 **Plug-and-play**: **matcher-agnostic** — any point matcher that outputs 2D correspondences can be wrapped as a thin adapter, with no retraining. **7 integrations ship in this repo** (SP+SG, LoFTR, ASpanFormer, ELoFTR, DKM, DUSt3R, MASt3R), covering sparse, semi-dense and dense matching.
- 📈 **Consistent gains**: e.g. **+11.2 Pose AUC@5** on MegaDepth-1500 for MASt3R (46.34 → 57.58) with DMESA. See [Results](#results).
- 🧩 **Modular**: every component is a `class` + `yaml` pair, so you can combine area matchers, point matchers and fusion modules with one line of config.

---

## 📰 News
- **2025-11**: [MASt3R](https://github.com/naver/mast3r) can now serve as the coarse matcher for DMESA and MESA-free area matching: [`demo_dmesa_mast3r.yaml`](conf/experiment/demo_dmesa_mast3r.yaml), [`demo_mesaf_mast3r.yaml`](conf/experiment/demo_mesaf_mast3r.yaml). It significantly improves generalization. Note that MESA-free is relatively slow with MASt3R.
- **2025-10**: Added support for [MASt3R](https://github.com/naver/mast3r), [DUSt3R](https://github.com/naver/dust3r) and [ELoFTR](https://zju3dv.github.io/efficientloftr/), with [expected results](#results).
- **2025-01**: Added a [Windows 11 manual (中文)](assets/run_MESA_on_win11.md). Thanks [@MY-QY](https://github.com/MY-QY)!
- **2024-11**: Added a single image-pair [demo](#-quick-start).
- **2024-09**: Added [SAM2](https://github.com/facebookresearch/segment-anything-2) support for [segmentation preprocessing](#segmentation-preprocessing).

## 🖼️ Qualitative Results
![Qua](assets/Qua.png)

<details>
<summary><b>Continuous matching of SGAM</b> (top to bottom: SGAM, SGAM + ASpan, ASpan)</summary>

![gif](docs/static/images/QR1.gif)
</details>

## Contents
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Segmentation Preprocessing](#segmentation-preprocessing)
- [Configuration Guide](#-configuration-guide)
- [Benchmark](#-benchmark)
- [Results](#results)
- [Citation](#-citation)

---

## 🛠 Installation

```bash
# 1. Clone with submodules (point matchers, SAM and MASt3R are git submodules)
git clone --recursive https://github.com/Easonyesheng/A2PM-MESA
cd A2PM-MESA
# already cloned without --recursive?  ->  git submodule update --init --recursive

# 2. Create the environment
conda create -n A2PM python=3.8 -y
conda activate A2PM

# 3. Install PyTorch (tested with 2.0.0 + CUDA 11.8; other versions should also work)
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 torchaudio==2.0.1 \
    --index-url https://download.pytorch.org/whl/cu118

# 4. Install the remaining dependencies
pip install -r requirements.txt
```

> [!TIP]
> On Windows 11, see the [step-by-step manual (中文)](assets/run_MESA_on_win11.md).
>
> MASt3R and DUSt3R need their own environment. See [MASt3R & DUSt3R notes](#mast3r--dust3r).

Pre-trained weights are **not** included. Download the weights for the point matcher you use and set the path in its `conf/point_matcher/*.yaml`.

## 🚀 Quick Start

A sample pair from ETH3D, with SAM results and intrinsics, is included in [`demo/`](demo/).

```bash
cd scripts
python demo.py +experiment=demo out_path=/path/to/save/results
```

- Entry point: [`scripts/demo.py`](scripts/demo.py). Config: [`conf/experiment/demo.yaml`](conf/experiment/demo.yaml) (DMESA + EGAM + SP/SG by default).
- Other ready-made pipelines: `conf/experiment/demo_*.yaml`, for example `python demo.py +experiment=demo_eloftr`.
- Use `geo_area_matcher: gam` to **draw** the matching results. `egam` needs camera intrinsics (`demo/intrins/`). Without intrinsics, use `gam`.
- Your own images need SAM results in `samres/`. See [Segmentation Preprocessing](#segmentation-preprocessing).

<details>
<summary><b>Which part of this README do I need?</b></summary>

| I want to… | Go to |
|:--|:--|
| check that my environment works | [Quick Start](#-quick-start) |
| reproduce numbers on ScanNet / MegaDepth | [Segmentation Preprocessing](#segmentation-preprocessing) → [Benchmark](#-benchmark) |
| plug in my own point / area matcher | [Configuration Guide](#-configuration-guide) |
</details>

## Segmentation Preprocessing

The area matchers rely on SAM masks, so these must be computed first.

1. A forked SAM is provided as a submodule in [`SAM/`](SAM/). Install it:
   ```bash
   cd SAM && pip install -e . && cd ..
   pip install opencv-python pycocotools matplotlib onnxruntime onnx
   ```
2. [Download](https://github.com/facebookresearch/segment-anything#model-checkpoints) `sam_vit_h_4b8939.pth` into `SAM/`. Otherwise, edit `sam_model_path` in [`segmentor/ImgSAMSeg.py`](segmentor/ImgSAMSeg.py#L37).
3. Run segmentation following the examples in [`segmentor/sam_seg.sh`](segmentor/sam_seg.sh).

<details>
<summary><b>Using SAM2</b></summary>

- Set `--sam_name SAM2` in `segmentor/sam_seg.sh` and set the checkpoint path in [`segmentor/ImgSAMSeg.py`](segmentor/ImgSAMSeg.py#L48).
- SAM2 is faster but tends to produce fewer masks than SAM ([issue](https://github.com/facebookresearch/segment-anything-2/issues/148)).
- If you hit a Hydra initialization error, add this to `SAM2/sam2/__init__.py`:
  ```python
  from hydra.core.global_hydra import GlobalHydra
  GlobalHydra.instance().clear()
  ```
  </details>

---

## ⚙️ Configuration Guide

The code uses [Hydra](https://hydra.cc/docs/intro/). Each component is a Python class instantiated from a `yaml` file **with the same name**, and an *experiment* file in `conf/experiment/` composes them:

```
conf/
├── dataset/           # ScanNet1500, MegaDepth1500, demo pair      →  dataloader/
├── area_matcher/      # sem_area_matcher (SGAM), mesa-f, dmesa     →  area_matchers/
├── point_matcher/     # spsg, loftr, aspan, eloftr, dkm, dust3r, mast3r  →  point_matchers/
├── geo_area_matcher/  # gam, egam                                  →  geo_area_matchers/
├── evaler/            # instance_eval                              →  metric/
└── experiment/        # full pipelines: a2pm_{AM}_{GAM}_{PM}_{dataset}.yaml, demo*.yaml
```

To add a new component, add a class in the code folder and a `yaml` with the same name in the config folder.

<details>
<summary><b>Dataset</b></summary>

- Dataloaders are provided for **ScanNet1500** and **MegaDepth1500**. Download them following [LoFTR](https://github.com/zju3dv/LoFTR) and set the paths in `conf/dataset/`.
- Set the segmentation fields as well:
  - `sem_mode`: `SAM`, `SEEM` or `GT`
  - `sem_folder`: folder containing the segmentation results
  - `sem_post`: file extension (ScanNet: `npy` for `SAM`, `png` for `SEEM`/`GT`)
- Add a new dataset with a loader in `dataloader/` and a config in `conf/dataset/`.
</details>

<details>
<summary><b>Area matching</b>: the core of A2PM</summary>

Area matching finds semantic area correspondences, reducing matching redundancy before point matching.

| Area matcher | Code | Config | Notes |
|:--|:--|:--|:--|
| SGAM | `area_matchers/sem_am.py` | `conf/area_matcher/sem_area_matcher.yaml` | [paper](https://arxiv.org/abs/2305.00194), [early code](https://github.com/Easonyesheng/SGAM) |
| MESA-free | `area_matchers/mesa.py` | `conf/area_matcher/mesa-f.yaml` | Training-free MESA. Replaces the learned area similarity with off-the-shelf patch matching (as in DMESA). Easier to use, slightly lower accuracy than the original MESA |
| DMESA | `area_matchers/dmesa.py` | `conf/area_matcher/dmesa.yaml` | Dense counterpart of MESA, more efficient and flexible |
</details>

<details>
<summary><b>Point matching</b></summary>

| Type | Matchers |
|:--|:--|
| Sparse | [SuperPoint + SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork) |
| Semi-dense | [ASpanFormer](https://github.com/apple/ml-aspanformer), [LoFTR](https://github.com/zju3dv/LoFTR), [ELoFTR](https://github.com/zju3dv/efficientloftr) |
| Dense | [DKM](https://github.com/Parskatt/DKM), [MASt3R](https://github.com/naver/mast3r), [DUSt3R](https://github.com/naver/dust3r) |

- Adapters live in `point_matchers/` (each subclasses `AbstractPointMatcher` and implements a single `match()` method) with their configs in `conf/point_matcher/`. The table lists the **7 integrations that ship here**, not a closed set — any matcher that outputs 2D correspondences can be added without touching the rest of the pipeline.
- The submodules are forks with their internal import paths already fixed, so clone with `--recursive`.
- Download the pre-trained weights and set their paths in the corresponding `yaml`.
</details>

<details id="mast3r--dust3r">
<summary><b>MASt3R &amp; DUSt3R notes</b></summary>

1. Fetch the nested submodules: run `git submodule update --init --recursive` inside `reconer/mast3r/` to get `dust3r` and `dust3r/croco`.
2. Create the environment following the [MASt3R repo](https://github.com/naver/mast3r), then:
   ```bash
   pip install loguru hydra-core seaborn kornia yacs pytorch-lightning PyMaxFlow
   ```
3. Weights: [`conf/point_matcher/mast3r.yaml`](conf/point_matcher/mast3r.yaml) and [`dust3r.yaml`](conf/point_matcher/dust3r.yaml) use the Hugging Face model ids `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` and `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` by default. These are downloaded automatically the first time you run them. To use local checkpoints ([download](https://github.com/naver/mast3r?tab=readme-ov-file#mast3r-model)), set `weight_path` to the `.pth` file. For MASt3R as the **area** matcher, also set `mast3r_weight_path` (an HF id or a local path) in:
   - [`conf/experiment/demo_dmesa_mast3r.yaml`](conf/experiment/demo_dmesa_mast3r.yaml#L75)
   - [`conf/experiment/demo_mesaf_mast3r.yaml`](conf/experiment/demo_mesaf_mast3r.yaml#L69)
4. Run: `cd scripts && python demo.py +experiment=demo_dmesa_mast3r`
</details>

<details>
<summary><b>Match fusion (Geometry Area Matching)</b></summary>

Matches from all area pairs are fused by geometry area matching:

| Module | Code | Config |
|:--|:--|:--|
| GAM (from [SGAM](https://arxiv.org/abs/2305.00194)) | `geo_area_matchers/gam.py` | `conf/geo_area_matcher/gam.yaml` |
| EGAM (more effective, needs intrinsics) | `geo_area_matchers/egam.py` | `conf/geo_area_matcher/egam.yaml` |
</details>

<details>
<summary><b>Evaluation</b></summary>

- Metrics in `metric/`: pose estimation AUC, mean matching accuracy (MMA) and area matching accuracy.
- `metric/instance_eval.py` evaluates each pair and is called from `scripts/test_a2pm.py`.
- `metric/eval_ratios.py` aggregates the results of a whole benchmark run.
</details>

---

## 📊 Benchmark

Scripts follow the naming scheme `scripts/{area-matcher}-{point-matcher}-{dataset}.sh`:

```bash
cd scripts
./dmesa-dkm-md.sh            # DMESA + DKM on MegaDepth1500

# aggregate metrics; --root_folder is ${project_name}-res from the shell script
python ../metric/eval_ratios.py --root_folder dmesa-dkm-md-eval-res
```

> [!IMPORTANT]
> Before running a benchmark script, set `exp_root_path` in the `.sh` file to your clone of this repo, and set `out_path` in the corresponding `conf/experiment/*.yaml`.
> `eval_ratios.py` reads results from `<repo>/res` by default. If your `out_path` points elsewhere, pass `--root_path /your/output/root`.

The full pipeline is [`scripts/test_a2pm.py`](scripts/test_a2pm.py). Switch methods by changing `+experiment=...` in the shell script.

## Results

Relative pose AUC (%) produced by the scripts in this repo. **Bold** marks the best result in each row.

<table>
<tr><th>Point matcher</th><th>Dataset (input size)</th><th>Metric</th><th>Baseline</th><th>+ MESA-free</th><th>+ DMESA</th></tr>
<tr><td rowspan="6"><b>DKM</b></td><td rowspan="3">ScanNet1500 (640×480)</td><td>AUC@5</td><td>30.26</td><td><b>31.64</b></td><td>30.96</td></tr>
<tr><td>AUC@10</td><td>51.51</td><td><b>52.80</b></td><td>52.41</td></tr>
<tr><td>AUC@20</td><td>69.43</td><td><b>70.08</b></td><td>69.74</td></tr>
<tr><td rowspan="3">MegaDepth1500 (832×832)</td><td>AUC@5</td><td>63.61</td><td>63.85</td><td><b>65.65</b></td></tr>
<tr><td>AUC@10</td><td>76.75</td><td>77.38</td><td><b>78.46</b></td></tr>
<tr><td>AUC@20</td><td>85.72</td><td>86.47</td><td><b>86.97</b></td></tr>
<tr><td rowspan="6"><b>MASt3R</b></td><td rowspan="3">ScanNet1500 (512×512)</td><td>AUC@5</td><td>28.25</td><td>32.79</td><td><b>34.23</b></td></tr>
<tr><td>AUC@10</td><td>51.01</td><td>55.13</td><td><b>56.23</b></td></tr>
<tr><td>AUC@20</td><td>69.69</td><td>72.60</td><td><b>73.42</b></td></tr>
<tr><td rowspan="3">MegaDepth1500 (512×512)</td><td>AUC@5</td><td>46.34</td><td>53.98</td><td><b>57.58</b></td></tr>
<tr><td>AUC@10</td><td>63.02</td><td>69.99</td><td><b>72.00</b></td></tr>
<tr><td>AUC@20</td><td>76.50</td><td>81.80</td><td><b>82.86</b></td></tr>
<tr><td rowspan="6"><b>DUSt3R</b></td><td rowspan="3">ScanNet1500 (512×512)</td><td>AUC@5</td><td>15.84</td><td>20.72</td><td><b>23.01</b></td></tr>
<tr><td>AUC@10</td><td>32.69</td><td>39.14</td><td><b>42.89</b></td></tr>
<tr><td>AUC@20</td><td>49.36</td><td>56.62</td><td><b>60.86</b></td></tr>
<tr><td rowspan="3">MegaDepth1500 (512×512)</td><td>AUC@5</td><td>15.99</td><td><b>25.94</b></td><td>24.48</td></tr>
<tr><td>AUC@10</td><td>33.69</td><td><b>44.04</b></td><td>42.37</td></tr>
<tr><td>AUC@20</td><td>53.51</td><td><b>61.83</b></td><td>61.04</td></tr>
<tr><td rowspan="3"><b>ELoFTR</b></td><td rowspan="3">ScanNet1500 (640×480)</td><td>AUC@5</td><td>22.15</td><td><b>23.62</b></td><td>23.07</td></tr>
<tr><td>AUC@10</td><td>41.08</td><td><b>42.37</b></td><td>41.66</td></tr>
<tr><td>AUC@20</td><td>57.91</td><td><b>58.66</b></td><td>58.27</td></tr>
</table>

Configs: `conf/experiment/a2pm_{mesa|dmesa}_egam_{dkm|mast3r|dust3r|eloftr}_{megadepth|scannet}.yaml`. MASt3R and DUSt3R use 512×512 inputs and ELoFTR uses 640×480, matching their training resolutions. ELoFTR was evaluated on ScanNet1500 only, with official weights.

<details>
<summary><b>Notes on reproducibility</b></summary>

- These numbers were obtained **before a GAM bug fix** in [`200e33a`](https://github.com/Easonyesheng/A2PM-MESA/tree/200e33af8192308fff5ee1055280334b7aa3befd). Results from later commits may differ slightly, and `alpha_list` may need retuning.
- The random seed is fixed to `2` (see `scripts/test_a2pm.py`), whereas the paper did not fix it. DMESA numbers therefore differ slightly from the paper, but the trends are the same.
- MESA-free is a little less accurate than the paper version of MESA, but it still improves on the baselines.
- Default parameters are **not** tuned for each area matcher + point matcher combination. Tuning for a specific dataset or task can improve results further.
</details>

---

## 📖 Citation

If you find this work useful, please consider citing:

```bibtex
@article{zhang2026dmesa,
  title   = {MESA: Effective Matching Redundancy Reduction by Semantic Area Segmentation},
  author  = {Zhang, Yesheng and Shen, Shuhan and Zhao, Xu},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume  = {48},
  number  = {4},
  pages   = {4454--4472},
  year    = {2026},
  doi     = {10.1109/TPAMI.2025.3644296}
}

@inproceedings{zhang2024mesa,
  title     = {MESA: Matching Everything by Segmenting Anything},
  author    = {Zhang, Yesheng and Zhao, Xu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {20217--20226},
  year      = {2024}
}

@article{zhang2026sgam,
  title   = {Searching from Area to Point: A Semantic Guided Framework with Geometric Consistency for Accurate Feature Matching},
  author  = {Zhang, Yesheng and Zhao, Xu},
  journal = {Pattern Recognition},
  volume  = {179},
  pages   = {113920},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.113920}
}
```

## 🙏 Acknowledgement

This project builds on these excellent works: [SAM](https://github.com/facebookresearch/segment-anything), [SuperPoint + SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork), [ASpanFormer](https://github.com/apple/ml-aspanformer), [LoFTR](https://github.com/zju3dv/LoFTR), [ELoFTR](https://github.com/zju3dv/efficientloftr), [DKM](https://github.com/Parskatt/DKM), [DUSt3R](https://github.com/naver/dust3r), [MASt3R](https://github.com/naver/mast3r) and [SGAM](https://github.com/Easonyesheng/SGAM).
