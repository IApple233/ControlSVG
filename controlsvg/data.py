import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import BatchFeature

from .codec import BOS_TOKEN_ID, EOS_TOKEN_ID
from .dvf import (
    DVF_SYSTEM,
    STANDARD_SYSTEM,
    FeedbackPackReader,
    encode_feedback_image,
    is_color_token,
    make_condition_inputs,
    resolve_path,
)


def composite_white(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def extract_canny(
    image: Image.Image,
    size: int = 448,
    low_threshold: int = 100,
    high_threshold: int = 200,
) -> Image.Image:
    """Convert an RGB/RGBA image into a white-on-black Canny edge map."""
    rgb = composite_white(image).resize((size, size), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low_threshold, high_threshold)
    return Image.fromarray(edges).convert("RGB")


class SVGDataset(torch.utils.data.Dataset):
    """JSONL manifest dataset for ControlSVG training and evaluation."""

    def __init__(self, manifest_path: str | Path):
        path = Path(manifest_path)
        with path.open("r", encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if not self.rows:
            raise ValueError(f"Empty manifest: {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


class SVGCollator:
    """Collate single-example batches for standard or DVF ControlSVG training."""

    def __init__(
        self,
        processor,
        max_seq_length: int = 8192,
        *,
        dvf: bool = True,
        system_prompt: str | None = None,
        root: str | Path | None = None,
    ):
        self.processor = processor
        self.max_seq_length = max_seq_length
        self.dvf = dvf
        self.system_prompt = system_prompt or (DVF_SYSTEM if dvf else STANDARD_SYSTEM)
        self.root = Path(root) if root is not None else None
        self.pack_reader = FeedbackPackReader(root=self.root) if dvf else None

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError("SVGCollator expects per-device batch_size=1")
        row = rows[0]

        cond_path = row.get("condition") or row.get("canny")
        with Image.open(resolve_path(cond_path, self.root)) as im:
            cond_img = im.convert("RGB")
        base = make_condition_inputs(
            self.processor,
            cond_img,
            row["prompt"],
            system_prompt=self.system_prompt,
        )

        raw_tokens = np.load(resolve_path(row["tokens"], self.root), allow_pickle=False)
        if raw_tokens.ndim != 1 or len(raw_tokens) < 2:
            raise ValueError(f"Invalid SVG token file for {row.get('id')}")
        if int(raw_tokens[0]) != BOS_TOKEN_ID or int(raw_tokens[-1]) != EOS_TOKEN_ID:
            raise ValueError(f"Missing BOS/EOS in SVG tokens for {row.get('id')}")

        split_path = int(row.get("dvf_split_path", 0) or 0) if self.dvf else 0
        if split_path <= 0:
            tokens = torch.from_numpy(raw_tokens).long().unsqueeze(0)
            prompt_len = base["input_ids"].shape[1]
            total_len = prompt_len + tokens.shape[1]
            if total_len > self.max_seq_length:
                raise ValueError(f"Sequence exceeds max_seq_length ({total_len} > {self.max_seq_length}): {row.get('id')}")
            input_ids = torch.cat([base["input_ids"], tokens], dim=1)
            return BatchFeature(
                {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones_like(input_ids),
                    "pixel_values": base["pixel_values"],
                    "image_grid_thw": base["image_grid_thw"],
                    "labels": torch.cat([torch.full((1, prompt_len), -100, dtype=torch.long), tokens], dim=1),
                }
            )

        prefix_body_len = int(row["dvf_prefix_body_tokens"])
        if not (1 <= prefix_body_len <= len(raw_tokens) - 2):
            raise ValueError(f"Invalid dvf_prefix_body_tokens={prefix_body_len} for {row.get('id')}")

        prefix_np = raw_tokens[: 1 + prefix_body_len]
        suffix_np = raw_tokens[1 + prefix_body_len :]
        if not is_color_token(int(prefix_np[-1])):
            raise ValueError(f"DVF split must end on a fill color token: {row.get('id')}")
        if len(suffix_np) == 0:
            raise ValueError(f"Empty DVF suffix for {row.get('id')}")

        fb_img = self.pack_reader.read_image(row)
        fb = encode_feedback_image(self.processor, fb_img)

        prefix_t = torch.from_numpy(prefix_np).long().unsqueeze(0)
        suffix_t = torch.from_numpy(suffix_np).long().unsqueeze(0)
        cond_len = base["input_ids"].shape[1] + prefix_t.shape[1] + fb["input_ids"].shape[1]
        total_len = cond_len + suffix_t.shape[1]
        if total_len > self.max_seq_length:
            raise ValueError(f"Sequence exceeds max_seq_length ({total_len} > {self.max_seq_length}): {row.get('id')}")

        input_ids = torch.cat([base["input_ids"], prefix_t, fb["input_ids"], suffix_t], dim=1)
        return BatchFeature(
            {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "pixel_values": torch.cat([base["pixel_values"], fb["pixel_values"]], dim=0),
                "image_grid_thw": torch.cat([base["image_grid_thw"], fb["image_grid_thw"]], dim=0),
                "labels": torch.cat([torch.full((1, cond_len), -100, dtype=torch.long), suffix_t], dim=1),
            }
        )
