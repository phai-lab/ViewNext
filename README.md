<div align="center">

<h1>ViewNeXt: Diffusion-Based View Synthesis Revisited</h1>

<p>
<a href="https://arxiv.org/abs/2612.06207"><img src="https://img.shields.io/badge/arXiv-2612.06207-B31B1B?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://phai-lab.github.io/ViewNext/"><img src="https://img.shields.io/badge/Project-Page-2F80ED?logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="https://huggingface.co/Journey9ni/ViewNeXt"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-FFD21E" alt="Weights on Hugging Face"></a>
<a href="https://huggingface.co/spaces/Journey9ni/ViewNeXt"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-FFD21E" alt="Demo on Hugging Face"></a>
<a href="https://www.linkedin.com/pulse/viewnext-diffusion-based-view-synthesis-revisited-bangya-liu-voovc/"><img src="https://img.shields.io/badge/LinkedIn-Blog-0A66C2?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0yMC40NDcgMjAuNDUyaC0zLjU1NHYtNS41NjljMC0xLjMyOC0uMDI3LTMuMDM3LTEuODUyLTMuMDM3LTEuODUzIDAtMi4xMzYgMS40NDUtMi4xMzYgMi45Mzl2NS42NjdIOS4zNTFWOWgzLjQxNHYxLjU2MWguMDQ2Yy40NzctLjkgMS42MzctMS44NSAzLjM3LTEuODUgMy42MDEgMCA0LjI2NyAyLjM3IDQuMjY3IDUuNDU1djYuMjg2ek01LjMzNyA3LjQzM2MtMS4xNDQgMC0yLjA2My0uOTI2LTIuMDYzLTIuMDY1IDAtMS4xMzguOTItMi4wNjMgMi4wNjMtMi4wNjMgMS4xNCAwIDIuMDY0LjkyNSAyLjA2NCAyLjA2MyAwIDEuMTM5LS45MjUgMi4wNjUtMi4wNjQgMi4wNjV6bTEuNzgyIDEzLjAxOUgzLjU1NVY5aDMuNTY0djExLjQ1MnpNMjIuMjI1IDBIMS43NzFDLjc5MiAwIDAgLjc3NCAwIDEuNzI5djIwLjU0MkMwIDIzLjIyNy43OTIgMjQgMS43NzEgMjRoMjAuNDUxQzIzLjIgMjQgMjQgMjMuMjI3IDI0IDIyLjI3MVYxLjcyOUMyNCAuNzc0IDIzLjIgMCAyMi4yMjIgMGguMDAzeiIvPjwvc3ZnPg%3D%3D" alt="Blog on LinkedIn"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3DA639" alt="License: Apache-2.0"></a>
</p>

<p>
<a href="https://jzh15.github.io/">Jian&nbsp;Zhang</a><sup>1*</sup>,
<a href="https://neutrinoliu.github.io/">Bangya&nbsp;Liu</a><sup>2,3*</sup>,
<a href="https://nuochen1203.github.io/">Nuo&nbsp;Chen</a><sup>1</sup>,
<a href="https://haohww.github.io/">Hao&nbsp;Wang</a><sup>1,4</sup>,
<a href="https://qurini.github.io/">Sisong&nbsp;Bei</a><sup>5</sup>,
<a href="https://gongxinyuu.github.io/">Xinyu&nbsp;Gong</a><sup>6</sup>,<br>
<a href="https://profiles.stanford.edu/gordon-wetzstein">Gordon&nbsp;Wetzstein</a><sup>7</sup>,
<a href="https://www.yipeng.dev/">Yipeng&nbsp;Wang</a><sup>2</sup>,
<a href="https://zhiwenfan.github.io/">Zhiwen&nbsp;Fan</a><sup>1&dagger;</sup>
</p>

<p>
<sup>1</sup>PHAI&nbsp;Lab,&nbsp;TAMU&nbsp;
<sup>2</sup>2077AI&nbsp;
<sup>3</sup>UW-Madison&nbsp;
<sup>4</sup>Google&nbsp;DeepMind&nbsp;
<sup>5</sup>Amazon&nbsp;
<sup>6</sup>Adobe&nbsp;
<sup>7</sup>Stanford
<br>
<sub><sup>*</sup>Equal contribution&nbsp;&nbsp;<sup>&dagger;</sup>Corresponding author</sub>
</p>

<a href="https://phai-lab.github.io/ViewNext/"><img src="assets/teaser.webp" width="100%" alt="ViewNeXt"></a>

</div>

## News

- [Dec 4, 2026] Inference code, the weights of the paper's model and a 6-step distilled model are released, with an
  online [demo](https://huggingface.co/spaces/Journey9ni/ViewNeXt).

## About

ViewNeXt is a novel view synthesis model: given one or a few posed images of a scene, it generates the scene from new
camera viewpoints. A single model produces either images at target camera poses (sparse views) or a video that
follows a camera path frame by frame (trajectories).

## Getting Started

Clone the repository and install the dependencies (Linux, Python 3.10+, one NVIDIA GPU):

```bash
git clone --single-branch https://github.com/phai-lab/ViewNext.git && cd ViewNext
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[sift]'
```

Download the base model (MiniMax-H3, under the MiniMax-H3 Community License) and our adapter:

```bash
hf download MiniMaxAI/MiniMax-H3 --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include 'FL2VA/transformer/*' 'FL2VA/video_vae/source/*' 'Ref2VA/text_encoder/*' 'Ref2VA/processor/*' \
  --local-dir models/MiniMax-H3
hf download Journey9ni/ViewNeXt --local-dir models/ViewNeXt
```

Run it on three photos of the Mip-NeRF 360 *bicycle* scene (fetched from the official archive):

```bash
python inference/examples/fetch_mipnerf360.py --output examples-data/bicycle
# write a caption of the photos with Gemma 4 (a 16 GB download on first use), or write your own
python -m inference caption --spec examples-data/bicycle/scene.json --output examples-data/bicycle/caption.txt
COMMON="--spec examples-data/bicycle/scene.json --caption-file examples-data/bicycle/caption.txt \
  --h3 models/MiniMax-H3/FL2VA --text-encoder models/MiniMax-H3/Ref2VA \
  --adapter models/ViewNeXt/viewnext.safetensors"
# image mode: new views at the target cameras
python -m inference generate --mode image $COMMON --output outputs/bicycle-image
# video mode: a 39-frame video along the camera path (reuses the caption encoded by the first run)
python -m inference generate --mode video $COMMON --caption-embedding outputs/bicycle-image/caption.pt \
  --output outputs/bicycle-video
```

Peak GPU memory is about 74 GiB at 768 px, 76 GiB with `viewnext-6step.safetensors` (the caption is encoded in a
separate process first); the base model needs
about 150 GB of disk.

## Model Weights

| File | Steps | Description |
| :-- | :-: | :-- |
| [`viewnext.safetensors`](https://huggingface.co/Journey9ni/ViewNeXt/blob/main/viewnext.safetensors) | 50 | The model of the paper (all reported results). |
| [`viewnext-6step.safetensors`](https://huggingface.co/Journey9ni/ViewNeXt/blob/main/viewnext-6step.safetensors) | 6 | Distilled from it with PDMD, for fast video mode. |

## Usage Details

<details>
<summary>Modes and options, captions, your own scenes, Python API</summary>

**Two modes.** *Image mode* generates one image per target camera; *video mode* generates a video that follows a
camera path frame by frame. The defaults are the settings of our evaluation, and all of them can be changed:

- image mode: short side 768 at the input's aspect ratio (`--width/--height`), one target per call
  (`--targets-per-call`, up to 21 views per call), 50 steps (`--steps`), the scheduler's default flow shift (`--shift`);
- video mode: 768 × 768 (`--size`), clips of 39 frames (`--chunk`; any length the video latents accept, 17n + 5
  frames such as 22, 39 or 56; training used 56 at 768 px), 50 steps, flow shift 12. Longer paths are split into
  clips that are each generated from the context photos. `--width/--height` generate a wide canvas that keeps the
  photos' full width: at 1376 × 768 it matched the square on our trajectory benchmark (LPIPS slightly better) and
  took about 1.9× as long. 1376 × 768 and 1152 × 768 are tested; other shapes are not.

Training used 1–7 context photos for image mode and 1–4 for video mode.

**Fewer steps.** In image mode, `viewnext.safetensors` with `--steps 6` samples about 6× faster and scored at least as
well as 50 steps on our sparse-view benchmark. In video mode, plain 6-step sampling is blurry; use the distilled
adapter for sharp 6-step videos (video mode with `viewnext.safetensors` at 50 steps remains the most faithful):

```bash
python -m inference generate --mode video --spec examples-data/bicycle/scene.json \
  --caption-embedding outputs/bicycle-image/caption.pt --h3 models/MiniMax-H3/FL2VA \
  --adapter models/ViewNeXt/viewnext-6step.safetensors --steps 6 --output outputs/bicycle-video-6step
```

**Captions.** The model was trained with a ~300-word description of the context photos on every sample, so always give
one (`--caption`, `--caption-file`, or `python -m inference caption`, which uses the training captioner
`google/gemma-4-E4B-it`). Pass `--caption-embedding OUT/caption.pt` to reuse an encoded caption.

**Your own scenes.** A scene is a JSON file; cameras are OpenCV-style (`"convention": "opengl"` flips them):

```text
{
  "contexts": [{"image": "a.jpg", "c2w": [[...4x4...]], "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]}],
  "targets": [{"c2w": [[...]], "K": [[...]], "size": [1280, 720]}],
  "trajectory": [[[...4x4...]], ...],
  "keyframes": [0, 19, 38], "frames": 39
}
```

`targets` are for image mode, `trajectory` for video mode (one pose per frame, or keyframes that are interpolated).
Photos must be undistorted. Camera motion is read in units of the scene depth seen by the contexts ("near depth"):
give it per context (`"near_depth"` or `--near-depth`) or let the CLI estimate it from `--points`, SIFT matches or the
cameras' optical axes. Video mode needs a smooth path (about 1–2° of rotation per frame).

**Python API.**

```python
from inference import NVSModel, load_scene
from inference.captions import load_embedding
from inference.near_depth import estimate

scene = load_scene("examples-data/bicycle/scene.json")
caption = load_embedding("outputs/bicycle-image/caption.pt")   # or: python -m inference encode-caption ...
depths, _ = estimate(scene.contexts, scene.trajectory)
model = NVSModel.load("models/MiniMax-H3/FL2VA", "models/ViewNeXt/viewnext.safetensors", mode="video")
frames = model.generate_video(scene.contexts, scene.trajectory, caption, depths)   # list of PIL images
```


**Reproducing the paper.** All results use `viewnext.safetensors` with the defaults above and Gemma 4 captions of the
context photos. Given the same inputs, video mode with `--seed 42` draws the same noise as our trajectory evaluation
(outputs can differ slightly across GPUs and attention kernels); image-mode scores agree statistically, since our
benchmark draws the noise per view. Benchmark data and scoring scripts are not included.

</details>

## Acknowledgements

ViewNeXt is built on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and
[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), its camera encoding builds on
[UCPE](https://github.com/chengzhag/UCPE), and the few-step model uses [PDMD](https://github.com/ZeamoxWang/pdmd).
We thank their authors and the authors of the datasets we trained on:
[DL3DV-10K](https://dl3dv-10k.github.io/DL3DV-10K/), [RealEstate10K](https://google.github.io/realestate10k/),
[MVImgNet](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet), [uCO3D](https://uco3d.github.io/),
[ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/), [CA-1M](https://github.com/apple-aiml-research/ml-cubifyanything)
and static scenes of [SpatialVID](https://nju-3dv.github.io/projects/SpatialVID/), whose terms remain with them.

## License

The code and the adapter weights are under the Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). MiniMax-H3
is not included and is governed by the MiniMax-H3 Community License, whose terms apply to any use of the adapters
with it.

## Citation

```bibtex
@article{zhang2026diffusion,
  title        = {Diffusion-Based View Synthesis Revisited},
  author       = {Zhang, Jian and Liu, Bangya and Chen, Nuo and Wang, Hao and Bei, Sisong and
                  Gong, Xinyu and Wetzstein, Gordon and Wang, Yipeng and Fan, Zhiwen},
  journal      = {arXiv preprint arXiv:2612.06207},
  year         = {2026}
}
```
