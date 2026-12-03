import hashlib
import io
import os
import random
from pathlib import Path

import cairosvg
from PIL import Image

from .codec import BOS_TOKEN_ID, EOS_TOKEN_ID, MODEL_BASE_OFFSETS

BASE_OFFSET = MODEL_BASE_OFFSETS["8B"]
COORD_START = BASE_OFFSET + 8
COORD_END = COORD_START + 40000
COLOR_START = BASE_OFFSET + 40011
COLOR_END = COLOR_START + 4098
ARC_START = BASE_OFFSET + 44501
ARC_END = ARC_START + 100

VISION_START_ID = 151652
VISION_END_ID = 151653
IMAGE_PAD_ID = 151655
FEEDBACK_IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"

STANDARD_SYSTEM = (
    "You are a helpful SVG Generation assistant. Generate an SVG using the "
    "provided Canny edge image and its text description."
)

DVF_SYSTEM = (
    "You are a helpful SVG Generation assistant. Generate an SVG using the "
    "provided Canny edge image and its text description. During generation, "
    "a rendered image of the currently generated SVG paths may be provided "
    "as visual feedback to help you predict the remaining paths."
)


def is_color_token(token: int, base_offset: int = BASE_OFFSET) -> bool:
    color_start = base_offset + 40011
    return color_start <= int(token) < color_start + 4098


def split_complete_paths(tokens, base_offset: int = BASE_OFFSET):
    """Segment an SVG token sequence into complete path-group spans."""
    raw = [int(t) for t in tokens]
    start = 1 if raw and raw[0] == BOS_TOKEN_ID else 0
    stop = raw.index(EOS_TOKEN_ID, start) if EOS_TOKEN_ID in raw[start:] else len(raw)
    body = raw[start:stop]

    coord_start = base_offset + 8
    color_start = base_offset + 40011
    arc_start = base_offset + 44501
    commands = {
        base_offset + 3: ("xy", "xy"),
        base_offset + 4: ("xy",),
        base_offset + 5: ("xy", "xy", "xy"),
        base_offset + 6: ("xy", "arc", "arc", "arc", "xy"),
        base_offset + 7: ("xy",),
    }

    pos = 0
    path_start = 0
    active = False
    reason = None
    spans = []

    while pos < len(body):
        tok = body[pos]
        if color_start <= tok < color_start + 4098:
            if not active:
                reason = "fill_without_path"
                break
            spans.append((path_start, pos + 1))
            active = False
            pos += 1
            path_start = pos
            continue

        arg_kinds = commands.get(tok)
        if arg_kinds is None:
            reason = "unexpected_token"
            break
        if not active and tok != base_offset + 3:
            reason = "path_without_move"
            break
        if pos + len(arg_kinds) >= len(body):
            reason = "incomplete_command"
            break

        valid = True
        for val, kind in zip(body[pos + 1 : pos + 1 + len(arg_kinds)], arg_kinds):
            if kind == "xy":
                valid &= coord_start <= val < coord_start + 40000
            else:
                valid &= arc_start <= val < arc_start + 100
        if not valid:
            reason = "invalid_command_argument"
            break

        active = True
        pos += 1 + len(arg_kinds)

    if reason is None and active:
        reason = "path_missing_fill_terminator"
    return body, spans, reason


def choose_breakpoints(
    num_paths: int,
    sample_key: str,
    *,
    seed: int = 42,
    max_splits: int = 3,
    include_eos_prob: float = 0.10,
):
    """Sample deterministic path-level visual feedback breakpoints in [1, num_paths]."""
    if num_paths <= 0 or max_splits <= 0:
        return []
    digest = hashlib.sha256(f"{seed}:{sample_key}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))

    add_eos = include_eos_prob > 0.0 and rng.random() < include_eos_prob
    if num_paths == 1:
        return [1] if add_eos else []

    avail = num_paths - 1
    inter_budget = max_splits - 1 if add_eos else max_splits
    m = min(avail, max(0, inter_budget))

    if m == 0:
        picks = []
    elif m >= avail:
        picks = list(range(1, num_paths))
    elif avail <= 2 * m:
        picks = sorted(rng.sample(range(1, num_paths), m))
    else:
        picks = []
        for stratum in range(m):
            lo = 1 + (stratum * avail) // m
            hi = 1 + ((stratum + 1) * avail) // m - 1
            picks.append(rng.randint(lo, max(lo, hi)))

    if add_eos:
        picks.append(num_paths)
    return picks


def render_svg_string(svg_code: str, size: int = 448) -> Image.Image:
    png = cairosvg.svg2png(
        bytestring=svg_code.encode("utf-8"),
        output_width=size,
        output_height=size,
    )
    rgba = Image.open(io.BytesIO(png)).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def render_svg_tokens(body_tokens, codec, size: int = 448):
    seq = [BOS_TOKEN_ID] + [int(t) for t in body_tokens] + [EOS_TOKEN_ID]
    svg = codec.decode(seq)
    rgb = render_svg_string(svg, size=size)
    return rgb, svg


def encode_png_bytes(image: Image.Image, compress_level: int = 1) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def resolve_path(path_str: str | Path, root: Path | None = None) -> Path:
    path = Path(path_str)
    if path.is_absolute() or root is None:
        return path
    return root / path


class FeedbackPackReader:
    """Process-safe reader for sharded binary PNG feedback packs."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else None
        self._pid = os.getpid()
        self._handles = {}

    def _get_handle(self, path_str: str):
        pid = os.getpid()
        if pid != self._pid:
            self.close()
            self._pid = pid
        handle = self._handles.get(path_str)
        if handle is None:
            handle = resolve_path(path_str, self.root).open("rb")
            self._handles[path_str] = handle
        return handle

    def read_image(self, row: dict) -> Image.Image:
        if row.get("feedback_pack"):
            handle = self._get_handle(row["feedback_pack"])
            handle.seek(int(row["feedback_offset"]))
            length = int(row["feedback_length"])
            raw = handle.read(length)
            if len(raw) != length:
                raise IOError(f"Short read from feedback pack for {row.get('id')}")
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB")
        if row.get("feedback_image"):
            with Image.open(resolve_path(row["feedback_image"], self.root)) as im:
                return im.convert("RGB")
        raise ValueError(f"Missing feedback image path for {row.get('id')}")

    def close(self):
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self):
        self.close()


def format_prompt_text(processor, prompt: str, system_prompt: str = DVF_SYSTEM) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def feedback_block_length(processor, image_size: int = 448) -> int:
    patch = processor.image_processor.patch_size
    merge = processor.image_processor.merge_size
    if image_size % (patch * merge):
        raise ValueError("image_size must be divisible by patch_size * merge_size")
    return 2 + (image_size // (patch * merge)) ** 2


def encode_feedback_image(processor, image: Image.Image):
    fb = processor(
        text=[FEEDBACK_IMAGE_PLACEHOLDER],
        images=[image],
        return_tensors="pt",
        padding=False,
    )
    ids = fb["input_ids"]
    if int(ids[0, 0]) != VISION_START_ID or int(ids[0, -1]) != VISION_END_ID:
        raise RuntimeError(f"Unexpected feedback vision tokens: {ids[0, 0]} .. {ids[0, -1]}")
    return fb


def make_condition_inputs(
    processor,
    condition_image: Image.Image,
    prompt: str,
    *,
    system_prompt: str = DVF_SYSTEM,
):
    text = format_prompt_text(processor, prompt, system_prompt=system_prompt)
    return processor(
        text=[text],
        images=[condition_image.convert("RGB")],
        return_tensors="pt",
        padding=False,
    )
