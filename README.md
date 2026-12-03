# ControlSVG

Official implementation of **ControlSVG: Exploring Controllable SVG Generation with Autoregressive Models** (NeurIPS 2026).

Qirui Li, Teng Hu, Ran Yi, Paul L. Rosin, Yu-Kun Lai

ControlSVG integrates spatial conditioning (e.g., Canny edges) into autoregressive SVG generation through two components:
- **Dynamic Visual Feedback (DVF)**: renders partially generated SVG paths during generation and re-injects the rendered canvas as visual feedback in a "See-and-Draw" loop.
- **Spatially Aware Coordinate Loss**: combines cross-entropy with a 2D Chebyshev neighborhood coordinate objective so coordinate predictions respect spatial proximity on the 200x200 SVG canvas.

## Installation

Python 3.10+ with CUDA and system `libcairo2` (required by `CairoSVG`) are needed.

```bash
git clone https://github.com/IApple233/ControlSVG.git
cd ControlSVG
pip install -r requirements.txt
```

If `libcairo2` is not installed on Ubuntu/Debian:

```bash
sudo apt-get update && sudo apt-get install -y libcairo2
```

## Model Weights

ControlSVG builds on [OmniSVG 1.1 8B](https://huggingface.co/OmniSVG/OmniSVG1.1_8B) and uses the tokenizer/image processor from [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).

Download the base weights and the ControlSVG LoRA checkpoint:

```bash
# Base OmniSVG 1.1 8B weights
huggingface-cli download OmniSVG/OmniSVG1.1_8B --local-dir checkpoints/OmniSVG1.1_8B

# Qwen2.5-VL-7B-Instruct processor / tokenizer files (weights not needed)
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct \
  --include "*.json" "merges.txt" "vocab.json" \
  --local-dir checkpoints/Qwen2.5-VL-7B-Instruct

# ControlSVG LoRA checkpoint
huggingface-cli download iapple1/ControlSVG --local-dir checkpoints/ControlSVG
```

Expected directory layout (the ControlSVG weights are also available at [iapple1/ControlSVG](https://huggingface.co/iapple1/ControlSVG)):

```text
checkpoints/
├── OmniSVG1.1_8B/
│   ├── config.json
│   └── pytorch_model.bin
├── Qwen2.5-VL-7B-Instruct/
│   ├── preprocessor_config.json
│   ├── tokenizer.json
│   └── ...
└── ControlSVG/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

## Inference

### Run on Included MMBench Cases

`examples/mmbench/` contains 12 cases (6 icons and 6 illustrations) with reference images, Canny edge maps, and prompts. After downloading the weights, run:

```bash
python scripts/infer.py \
  --base-model checkpoints/OmniSVG1.1_8B \
  --processor checkpoints/Qwen2.5-VL-7B-Instruct \
  --adapter checkpoints/ControlSVG \
  --manifest examples/mmbench/manifest.jsonl \
  --output outputs/mmbench
```

Outputs are written to `outputs/mmbench/`:
- `outputs/mmbench/<case_id>/prediction.svg`: generated vector graphic
- `outputs/mmbench/<case_id>/prediction.png`: rasterized output
- `outputs/mmbench/<case_id>/comparison.png`: reference, Canny input, and generated output side by side
- `outputs/mmbench/gallery.png`: overview sheet of all cases
- `outputs/mmbench/summary.json`: per-case statistics

Pass `--save-steps` to also save intermediate DVF rendered canvases under `outputs/mmbench/<case_id>/steps/`.

For multi-GPU inference:

```bash
torchrun --nproc_per_node=4 scripts/infer.py \
  --base-model checkpoints/OmniSVG1.1_8B \
  --processor checkpoints/Qwen2.5-VL-7B-Instruct \
  --adapter checkpoints/ControlSVG \
  --manifest examples/mmbench/manifest.jsonl \
  --output outputs/mmbench
```

### Run on a Single Image or Canny Edge Map

From an RGB/RGBA image (Canny edges are extracted automatically):

```bash
python scripts/infer.py \
  --base-model checkpoints/OmniSVG1.1_8B \
  --processor checkpoints/Qwen2.5-VL-7B-Instruct \
  --adapter checkpoints/ControlSVG \
  --image examples/mmbench/images/07_umbrella.png \
  --prompt "A simple illustration of a red umbrella with four beige polka dots surrounded by falling blue raindrops." \
  --output outputs/single
```

Or directly from a Canny edge map using `--canny` instead of `--image`.

## Training

Training data is not included in this repository. To train on your own SVG dataset:

### 1. Prepare Input Manifests

Create JSONL manifests (`train.jsonl` and `val.jsonl`) with one sample per line:

```json
{"id": "sample_001", "svg": "path/to/sample_001.svg", "prompt": "A minimalist icon of a blue paperclip."}
```

Optional fields: `"image"` (reference raster image; rendered from `"svg"` if omitted), `"condition"` (precomputed 448x448 Canny PNG), and `"tokens"` (precomputed `.npy` SVG token sequence).

### 2. Tokenize and Build DVF Packs

```bash
python scripts/prepare_data.py \
  --input path/to/raw_train.jsonl \
  --output-dir data \
  --split train \
  --processor checkpoints/Qwen2.5-VL-7B-Instruct

python scripts/prepare_data.py \
  --input path/to/raw_val.jsonl \
  --output-dir data \
  --split val \
  --processor checkpoints/Qwen2.5-VL-7B-Instruct
```

This writes `data/train_dvf.jsonl`, `data/val_dvf.jsonl`, encoded `.npy` token files, Canny images, and sharded visual-feedback PNG packs. Pass `--no-dvf` to build a standard non-DVF dataset.

### 3. Train

Edit `configs/train_dvf.json` to match your paths and batch size, then launch training:

```bash
# Single GPU
python scripts/train.py --config configs/train_dvf.json

# Multi-GPU (DDP)
torchrun --nproc_per_node=8 scripts/train.py --config configs/train_dvf.json
```

To resume from a saved checkpoint:

```bash
torchrun --nproc_per_node=8 scripts/train.py \
  --config configs/train_dvf.json \
  --resume outputs/train/checkpoint-1000
```

## Tests

```bash
pytest -q tests
```

## Citation

```bibtex
@inproceedings{li2026controlsvg,
  title={ControlSVG: Exploring Controllable SVG Generation with Autoregressive Models},
  author={Li, Qirui and Hu, Teng and Yi, Ran and Rosin, Paul L. and Lai, Yu-Kun},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements

This codebase builds on [OmniSVG](https://github.com/OmniSVG/OmniSVG), [DeepSVG](https://github.com/alexandre01/deepsvg), and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL).

## License

Released under the [MIT License](LICENSE). Third-party code under `deepsvg/` follows its upstream license.
