import inspect
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .codec import BOS_TOKEN_ID, EOS_TOKEN_ID, VOCAB_SIZE


def _resolve_weights_file(model_name_or_path: str, filename: str) -> Path:
    local = Path(model_name_or_path)
    if local.is_dir():
        path = local / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {filename} in {local}")
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=model_name_or_path, filename=filename))


def _remap_base_state_for_model(state: dict, model: torch.nn.Module) -> dict:
    if not hasattr(model.model, "language_model"):
        return state
    remapped = {}
    for k, v in state.items():
        if k.startswith("model.") and not k.startswith("model.language_model.") and not k.startswith("model.visual."):
            remapped["model.language_model." + k[len("model.") :]] = v
        elif k.startswith("visual."):
            remapped["model.visual." + k[len("visual.") :]] = v
        else:
            remapped[k] = v
    return remapped


def _remap_adapter_state_for_model(state: dict, model: torch.nn.Module) -> dict:
    has_lm = hasattr(model.base_model.model.model, "language_model")
    if has_lm:
        src = "base_model.model.model.layers."
        dst = "base_model.model.model.language_model.layers."
    else:
        src = "base_model.model.model.language_model.layers."
        dst = "base_model.model.model.layers."
    return {
        (dst + k[len(src) :] if k.startswith(src) else k): v
        for k, v in state.items()
    }


def load_base_model(
    model_name_or_path: str,
    device: str | torch.device = "cuda",
    attention: str = "sdpa",
) -> Qwen2_5_VLForConditionalGeneration:
    """Load an OmniSVG 1.1 checkpoint into Qwen2.5-VL with strict weight matching."""
    is_local = Path(model_name_or_path).is_dir()
    config = AutoConfig.from_pretrained(model_name_or_path, local_files_only=is_local)
    text_cfg = getattr(config, "text_config", config)
    if (
        text_cfg.vocab_size != VOCAB_SIZE
        or text_cfg.bos_token_id != BOS_TOKEN_ID
        or text_cfg.eos_token_id != EOS_TOKEN_ID
    ):
        raise ValueError(
            f"Unexpected OmniSVG config: vocab={text_cfg.vocab_size}, "
            f"bos={text_cfg.bos_token_id}, eos={text_cfg.eos_token_id}"
        )

    config._attn_implementation = attention
    config.use_cache = False

    weights_path = _resolve_weights_file(model_name_or_path, "pytorch_model.bin")
    state = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
    if all(k.startswith("transformer.") for k in state):
        state = {k[len("transformer.") :] : v for k, v in state.items()}

    with init_empty_weights():
        model = Qwen2_5_VLForConditionalGeneration(config)

    state = _remap_base_state_for_model(state, model)
    result = model.load_state_dict(state, strict=True, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {result}")

    model = model.to(device=device, dtype=torch.bfloat16)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _is_visual_module(name: str) -> bool:
    return name.startswith("visual.") or name.startswith("model.visual.") or ".visual." in name


def attach_lora(
    model: Qwen2_5_VLForConditionalGeneration,
    rank: int = 128,
    alpha: int = 256,
    dropout: float = 0.0,
):
    """Attach LoRA adapters to all language-model linear layers while freezing vision."""
    targets = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and not _is_visual_module(name)
    ]
    if not targets:
        raise RuntimeError("No target linear modules found for LoRA")

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def load_adapter(
    base_model: Qwen2_5_VLForConditionalGeneration,
    adapter_name_or_path: str,
    merge: bool = True,
):
    """Load a ControlSVG LoRA adapter onto a loaded OmniSVG base model."""
    cfg_path = _resolve_weights_file(adapter_name_or_path, "adapter_config.json")
    weights_path = _resolve_weights_file(adapter_name_or_path, "adapter_model.safetensors")

    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lora_cfg = LoraConfig(
        r=acfg["r"],
        lora_alpha=acfg["lora_alpha"],
        lora_dropout=acfg.get("lora_dropout", 0.0),
        target_modules=acfg["target_modules"],
        bias=acfg.get("bias", "none"),
        task_type=acfg.get("task_type", "CAUSAL_LM"),
    )
    model = get_peft_model(base_model, lora_cfg)

    state = _remap_adapter_state_for_model(load_file(str(weights_path)), model)
    incompatible = set_peft_model_state_dict(model, state)
    missing_lora = [k for k in incompatible.missing_keys if ".lora_" in k]
    if missing_lora or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Adapter weight mismatch: missing_lora={missing_lora[:5]}, "
            f"unexpected={incompatible.unexpected_keys[:5]}"
        )

    if merge:
        model = model.merge_and_unload()
    return model


def model_accepts_mm_token_type_ids(model) -> bool:
    target = model
    if hasattr(target, "module"):
        target = target.module
    if hasattr(target, "get_base_model"):
        target = target.get_base_model()
    try:
        return "mm_token_type_ids" in inspect.signature(target.forward).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def load_processor(
    model_name_or_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    image_size: int = 448,
):
    is_local = Path(model_name_or_path).is_dir()
    processor = AutoProcessor.from_pretrained(
        model_name_or_path,
        local_files_only=is_local,
        min_pixels=image_size * image_size,
        max_pixels=image_size * image_size,
    )
    processor.tokenizer.padding_side = "right"
    return processor
