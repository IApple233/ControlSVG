import numpy as np
import torch
from PIL import Image
from transformers import BatchFeature

from controlsvg.codec import BOS_TOKEN_ID, EOS_TOKEN_ID, SVGCodec
from controlsvg.data import SVGCollator
from controlsvg.dvf import (
    COLOR_START,
    IMAGE_PAD_ID,
    VISION_END_ID,
    VISION_START_ID,
    FeedbackPackReader,
    choose_breakpoints,
    encode_png_bytes,
    render_svg_tokens,
    split_complete_paths,
)
from controlsvg.inference import generate_svg

B = 152064
M, L, XY = B + 3, B + 4, B + 8
F1, F2, F3 = COLOR_START + 10, COLOR_START + 20, COLOR_START + 30
P1 = [M, XY, XY, L, XY + 20, L, XY + 4020, F1]
P2 = [M, XY + 30, XY + 30, L, XY + 50, L, XY + 4050, F2]
P3 = [M, XY + 60, XY + 60, L, XY + 80, L, XY + 4080, F3]


class _StubProcessor:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "PROMPT:" + messages[-1]["content"][-1]["text"]

    def __call__(self, text, images, return_tensors="pt", padding=False):
        if text[0] == "<|vision_start|><|image_pad|><|vision_end|>":
            ids = torch.tensor([[VISION_START_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, VISION_END_ID]], dtype=torch.long)
            pix = torch.full((4, 8), 2.0)
        else:
            ids = torch.tensor([[10, VISION_START_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, VISION_END_ID, 20]], dtype=torch.long)
            pix = torch.full((4, 8), 1.0)
        return BatchFeature(
            {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "pixel_values": pix,
                "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
            }
        )


def test_split_complete_paths():
    seq = [BOS_TOKEN_ID] + P1 + P2 + P3 + [EOS_TOKEN_ID]
    body, spans, reason = split_complete_paths(seq)
    assert reason is None
    assert len(spans) == 3
    assert body[spans[0][0] : spans[0][1]] == P1
    assert body[spans[1][0] : spans[1][1]] == P2
    assert body[spans[2][0] : spans[2][1]] == P3


def test_choose_breakpoints_deterministic():
    for n in (1, 2, 3, 5, 10, 30):
        picks = choose_breakpoints(n, f"item-{n}", seed=42, max_splits=3, include_eos_prob=0.1)
        assert len(picks) <= 3
        assert picks == sorted(set(picks))
        assert all(1 <= k <= n for k in picks)
        assert picks == choose_breakpoints(n, f"item-{n}", seed=42, max_splits=3, include_eos_prob=0.1)


def test_feedback_pack_roundtrip(tmp_path):
    codec = SVGCodec("8B")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
        '<path fill="#ff0000" d="M 10 10 L 90 10 L 90 90 L 10 90 Z"/>'
        '<path fill="#0000ff" d="M 110 110 L 180 110 L 180 180 L 110 180 Z"/>'
        "</svg>"
    )
    tokens = codec.encode(svg)
    body, spans, reason = split_complete_paths(tokens)
    assert reason is None and len(spans) == 2

    img, svg1 = render_svg_tokens(body[: spans[0][1]], codec, size=448)
    assert img.size == (448, 448)
    assert "#ff0000" in svg1 and "#0000ff" not in svg1

    raw = encode_png_bytes(img)
    pack = tmp_path / "pack.bin"
    pack.write_bytes(b"HEADER" + raw + b"TRAILER")
    reader = FeedbackPackReader(root=tmp_path)
    loaded = reader.read_image(
        {"id": "demo", "feedback_pack": "pack.bin", "feedback_offset": 6, "feedback_length": len(raw)}
    )
    assert np.array_equal(np.asarray(loaded), np.asarray(img))
    reader.close()


def test_dvf_collator_label_masking(tmp_path):
    Image.new("RGB", (448, 448), "black").save(tmp_path / "canny.png")
    Image.new("RGB", (448, 448), "white").save(tmp_path / "fb.png")
    toks = np.asarray([BOS_TOKEN_ID] + P1 + P2 + P3 + [EOS_TOKEN_ID], dtype=np.int64)
    np.save(tmp_path / "toks.npy", toks)

    collator = SVGCollator(_StubProcessor(), max_seq_length=256, dvf=True, root=tmp_path)

    full = collator([{"id": "x", "prompt": "p", "condition": "canny.png", "tokens": "toks.npy", "dvf_split_path": 0}])
    assert full["labels"][0, :6].tolist() == [-100] * 6
    assert full["labels"][0, 6:].tolist() == toks.tolist()

    prefix_len = len(P1) + len(P2)
    fb = collator(
        [
            {
                "id": "x#dvf",
                "prompt": "p",
                "condition": "canny.png",
                "tokens": "toks.npy",
                "dvf_split_path": 2,
                "dvf_prefix_body_tokens": prefix_len,
                "feedback_image": "fb.png",
            }
        ]
    )
    cond_len = 6 + (1 + prefix_len) + 4
    assert fb["pixel_values"].shape == (8, 8)
    assert fb["labels"][0, :cond_len].tolist() == [-100] * cond_len
    assert fb["labels"][0, cond_len:].tolist() == P3 + [EOS_TOKEN_ID]


def test_generate_svg_dvf_loop(tmp_path):
    cond = Image.new("RGB", (448, 448), "black")

    class _FakeCodec:
        def decode(self, ids):
            return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><path fill="#ff0000" d="M 10 10 L 50 10 L 50 50 Z"/></svg>'

    calls = []
    emissions = [P1, P2, P3, [EOS_TOKEN_ID]]

    class _FakeModel:
        def generate(self, input_ids, pixel_values, image_grid_thw, stopping_criteria, **kwargs):
            idx = len(calls)
            calls.append(int(image_grid_thw.shape[0]))
            cur = input_ids
            for tok in emissions[idx]:
                cur = torch.cat([cur, torch.tensor([[tok]], dtype=cur.dtype)], dim=1)
                if tok == EOS_TOKEN_ID or stopping_criteria(cur, None):
                    break
            return cur

    raw, info = generate_svg(
        _FakeModel(),
        _StubProcessor(),
        _FakeCodec(),
        cond,
        "shapes",
        device="cpu",
        dvf_every_k_paths=1,
        dvf_refresh_rate=0.0,
        max_new_tokens=128,
        max_seq_length=256,
        save_steps_dir=tmp_path / "steps",
    )
    assert raw == P1 + P2 + P3 + [EOS_TOKEN_ID]
    assert info["dvf_refreshes"] == 3
    assert calls == [1, 2, 2, 2]
    assert (tmp_path / "steps/step_01_paths_001.png").is_file()
