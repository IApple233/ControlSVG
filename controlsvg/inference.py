import random
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import StoppingCriteria, StoppingCriteriaList

from .codec import BOS_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID
from .dvf import (
    COLOR_END,
    COLOR_START,
    DVF_SYSTEM,
    IMAGE_PAD_ID,
    VISION_END_ID,
    VISION_START_ID,
    encode_feedback_image,
    make_condition_inputs,
    render_svg_tokens,
)
from .model import model_accepts_mm_token_type_ids
from .recovery import complete_path_prefix

VISION_BAD_WORDS = [[VISION_START_ID], [VISION_END_ID], [IMAGE_PAD_ID]]


class PathFeedbackStoppingCriteria(StoppingCriteria):
    """Stop after a completed path fill token when a visual-feedback refresh triggers."""

    def __init__(
        self,
        start_len: int,
        *,
        trigger_enabled: bool,
        refresh_rate: float,
        every_k_paths: int | None,
        min_paths: int,
        rng: random.Random,
        paths_so_far: int,
    ):
        self.start_len = start_len
        self.trigger_enabled = trigger_enabled
        self.refresh_rate = refresh_rate
        self.every_k_paths = every_k_paths
        self.min_paths = min_paths
        self.rng = rng
        self.paths_so_far = paths_so_far
        self.triggered = False

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if not self.trigger_enabled or input_ids.shape[1] <= self.start_len:
            return False
        token = int(input_ids[0, -1])
        if COLOR_START <= token < COLOR_END:
            self.paths_so_far += 1
            if self.paths_so_far >= self.min_paths:
                if self.every_k_paths is not None and self.every_k_paths > 0:
                    fire = self.paths_so_far % self.every_k_paths == 0
                else:
                    fire = self.refresh_rate > 0.0 and self.rng.random() < self.refresh_rate
                if fire:
                    self.triggered = True
                    return True
        return False


def generate_svg(
    model,
    processor,
    codec,
    condition_image: Image.Image,
    prompt: str,
    device: str | torch.device,
    *,
    system_prompt: str = DVF_SYSTEM,
    max_new_tokens: int = 4096,
    max_seq_length: int = 8192,
    dvf_refresh_rate: float = 0.3,
    dvf_every_k_paths: int | None = None,
    dvf_min_paths: int = 1,
    dvf_max_refreshes: int = 32,
    seed: int = 42,
    do_sample: bool = True,
    temperature: float = 0.3,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.05,
    save_steps_dir: str | Path | None = None,
):
    """Run See-and-Draw DVF inference for a Canny edge image and text prompt."""
    t_start = time.time()
    base = make_condition_inputs(processor, condition_image, prompt, system_prompt=system_prompt)
    prompt_ids = base["input_ids"]
    cond_pixel_values = base["pixel_values"]
    cond_grid_thw = base["image_grid_thw"]

    dev = torch.device(device)
    torch.random.default_generator.manual_seed(seed)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        torch.cuda.default_generators[idx].manual_seed(seed)

    rng = random.Random(seed + 9973)
    svg_body = []
    eos_seen = False
    latest_fb = None
    paths_seen = 0
    refreshes = 0
    render_failures = 0
    segments = 0

    if save_steps_dir is not None:
        save_steps_dir = Path(save_steps_dir)
        save_steps_dir.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    pass_mm_types = model_accepts_mm_token_type_ids(model)

    gen_kwargs = {
        "use_cache": True,
        "eos_token_id": EOS_TOKEN_ID,
        "bos_token_id": BOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "do_sample": do_sample,
        "repetition_penalty": repetition_penalty,
        "bad_words_ids": VISION_BAD_WORDS,
    }
    if do_sample:
        gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

    while len(svg_body) < max_new_tokens and not eos_seen:
        prefix_ids = torch.tensor([[BOS_TOKEN_ID] + svg_body], dtype=prompt_ids.dtype)
        use_fb = latest_fb is not None and (
            prompt_ids.shape[1] + prefix_ids.shape[1] + latest_fb[0].shape[1] + 8 <= max_seq_length
        )
        if use_fb:
            fb_ids, fb_pix, fb_grid = latest_fb
            input_ids = torch.cat([prompt_ids, prefix_ids, fb_ids], dim=1).to(dev)
            pixel_values = torch.cat([cond_pixel_values, fb_pix], dim=0).to(dev)
            image_grid_thw = torch.cat([cond_grid_thw, fb_grid], dim=0).to(dev)
        else:
            input_ids = torch.cat([prompt_ids, prefix_ids], dim=1).to(dev)
            pixel_values = cond_pixel_values.to(dev)
            image_grid_thw = cond_grid_thw.to(dev)

        attention_mask = torch.ones_like(input_ids)
        start_len = input_ids.shape[1]
        remaining_budget = min(max_new_tokens - len(svg_body), max_seq_length - start_len)
        if remaining_budget <= 0:
            break

        can_trigger = refreshes < dvf_max_refreshes and (
            (dvf_every_k_paths is not None and dvf_every_k_paths > 0) or dvf_refresh_rate > 0.0
        )
        stopper = PathFeedbackStoppingCriteria(
            start_len,
            trigger_enabled=can_trigger,
            refresh_rate=dvf_refresh_rate,
            every_k_paths=dvf_every_k_paths,
            min_paths=dvf_min_paths,
            rng=rng,
            paths_so_far=paths_seen,
        )

        call_kwargs = dict(gen_kwargs)
        if pass_mm_types:
            call_kwargs["mm_token_type_ids"] = (input_ids == IMAGE_PAD_ID).long()

        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                max_new_tokens=remaining_budget,
                stopping_criteria=StoppingCriteriaList([stopper]),
                **call_kwargs,
            )

        segments += 1
        paths_seen = stopper.paths_so_far
        new_tokens = generated[0, start_len:].cpu().tolist()
        if not new_tokens:
            break

        if EOS_TOKEN_ID in new_tokens:
            eos_pos = new_tokens.index(EOS_TOKEN_ID)
            svg_body.extend(new_tokens[:eos_pos])
            eos_seen = True
            break

        svg_body.extend(new_tokens)

        if not stopper.triggered:
            break

        kept, acc = complete_path_prefix([BOS_TOKEN_ID] + svg_body)
        if kept:
            try:
                fb_img, _ = render_svg_tokens(kept, codec, size=448)
                fb = encode_feedback_image(processor, fb_img)
                if prompt_ids.shape[1] + 1 + len(svg_body) + fb["input_ids"].shape[1] + 8 <= max_seq_length:
                    latest_fb = (fb["input_ids"], fb["pixel_values"], fb["image_grid_thw"])
                    refreshes += 1
                    if save_steps_dir is not None:
                        fb_img.save(save_steps_dir / f"step_{refreshes:02d}_paths_{acc['complete_paths']:03d}.png")
            except Exception:
                render_failures += 1
        else:
            render_failures += 1

    raw_tokens = list(svg_body) + ([EOS_TOKEN_ID] if eos_seen else [])
    info = {
        "dvf_refreshes": refreshes,
        "dvf_render_failures": render_failures,
        "dvf_segments": segments,
        "elapsed_seconds": round(time.time() - t_start, 3),
    }
    return raw_tokens, info
