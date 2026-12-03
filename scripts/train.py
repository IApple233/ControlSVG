"""Train ControlSVG LoRA adapters with Dynamic Visual Feedback and spatially aware loss."""

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers import get_cosine_schedule_with_warmup

from controlsvg.data import SVGCollator, SVGDataset
from controlsvg.dvf import DVF_SYSTEM, IMAGE_PAD_ID, STANDARD_SYSTEM
from controlsvg.loss import spatial_loss
from controlsvg.model import attach_lora, load_base_model, load_processor, model_accepts_mm_token_type_ids


def evaluate(model, loader, device, cfg, pass_mm_types=False):
    model.eval()
    totals = torch.zeros(4, device=device, dtype=torch.float64)
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            if pass_mm_types:
                batch["mm_token_type_ids"] = (batch["input_ids"] == IMAGE_PAD_ID).long()
            out = model(**batch, use_cache=False)
            loss, metrics = spatial_loss(
                out.logits,
                labels,
                ce_weight=cfg.get("ce_weight", 1.0),
                ncce_weight=cfg.get("ncce_weight", 1.0),
                radius=cfg.get("radius", 5),
            )
            n = metrics["supervised_tokens"]
            totals += torch.tensor(
                [float(loss) * n, float(metrics["ce"]) * n, float(metrics["ncce"]) * n, n],
                device=device,
                dtype=torch.float64,
            )
            del out, loss, batch, labels

    if dist.is_initialized():
        dist.all_reduce(totals)
    n_tok = max(1.0, float(totals[3]))
    model.train()
    return {
        "loss": float(totals[0] / n_tok),
        "ce": float(totals[1] / n_tok),
        "ncce": float(totals[2] / n_tok),
        "tokens": int(totals[3]),
    }


def save_checkpoint(raw_model, optimizer, scheduler, outdir: Path, step: int, epoch: int, next_batch: int, rank: int, world: int):
    ckpt_dir = outdir / f"checkpoint-{step}"
    tmp_dir = outdir / f".checkpoint-{step}.tmp"
    if rank == 0:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        raw_model.save_pretrained(tmp_dir, safe_serialization=True)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "epoch": epoch,
                "next_batch": next_batch,
            },
            tmp_dir / "training_state.pt",
        )
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        tmp_dir.replace(ckpt_dir)
    if world > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description="Train ControlSVG with LoRA.")
    parser.add_argument("--config", required=True, help="Path to JSON training config")
    parser.add_argument("--resume", default=None, help="Optional checkpoint directory to resume from")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    eff_bs = int(cfg.get("effective_batch_size", 8))
    if eff_bs % world != 0:
        raise ValueError(f"effective_batch_size ({eff_bs}) must be divisible by world_size ({world})")
    grad_accum = eff_bs // world

    outdir = Path(cfg["output_dir"])
    if rank == 0:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if world > 1:
        dist.barrier()

    dvf = bool(cfg.get("dvf", True))
    system_prompt = cfg.get("system_prompt") or (DVF_SYSTEM if dvf else STANDARD_SYSTEM)
    processor = load_processor(cfg.get("processor", "Qwen/Qwen2.5-VL-7B-Instruct"))
    data_root = cfg.get("data_root")

    train_ds = SVGDataset(cfg["train_manifest"])
    sampler = DistributedSampler(
        train_ds,
        num_replicas=world,
        rank=rank,
        shuffle=True,
        seed=seed,
        drop_last=True,
    )
    collator = SVGCollator(
        processor,
        max_seq_length=int(cfg.get("max_seq_length", 8192)),
        dvf=dvf,
        system_prompt=system_prompt,
        root=data_root,
    )
    train_loader = DataLoader(train_ds, batch_size=1, sampler=sampler, collate_fn=collator, num_workers=0)

    val_loader = None
    if cfg.get("val_manifest"):
        val_ds = SVGDataset(cfg["val_manifest"])
        eval_limit = int(cfg.get("eval_samples") or 0)
        if eval_limit > 0:
            val_indices = list(range(min(len(val_ds), eval_limit)))[rank::world]
        else:
            val_indices = list(range(len(val_ds)))[rank::world]
        val_loader = DataLoader(Subset(val_ds, val_indices), batch_size=1, collate_fn=collator, num_workers=0)

    base_model = load_base_model(cfg["base_model"], device=device)
    model = attach_lora(
        base_model,
        rank=int(cfg.get("lora_rank", 128)),
        alpha=int(cfg.get("lora_alpha", 256)),
        dropout=float(cfg.get("lora_dropout", 0.0)),
    )
    if world > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    raw_model = model.module if world > 1 else model
    pass_mm_types = model_accepts_mm_token_type_ids(raw_model)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg.get("learning_rate", 5e-5)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )

    updates_per_epoch = len(train_loader) // grad_accum
    if updates_per_epoch <= 0:
        raise ValueError("Dataset smaller than effective_batch_size")
    epochs = int(cfg.get("epochs", 3))
    total_steps = int(cfg["max_steps"]) if cfg.get("max_steps") else math.ceil(epochs * updates_per_epoch)
    warmup_steps = max(1, math.ceil(total_steps * float(cfg.get("warmup_ratio", 0.05))))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_step = 0
    start_epoch = 0
    start_batch = 0
    if args.resume:
        ckpt = Path(args.resume)
        set_peft_model_state_dict(raw_model, load_file(str(ckpt / "adapter_model.safetensors")))
        state = torch.load(ckpt / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step = int(state["step"])
        start_epoch = int(state["epoch"])
        start_batch = int(state["next_batch"])
        if rank == 0:
            print(f"Resumed from {ckpt} at step {start_step}", flush=True)

    save_every = int(cfg.get("save_every", 1000))
    eval_every = int(cfg.get("eval_every", 1000))
    log_every = int(cfg.get("log_every", 10))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))

    step = start_step
    finished = step >= total_steps
    model.train()
    optimizer.zero_grad(set_to_none=True)
    stats = torch.zeros(5, device=device, dtype=torch.float64)
    t_begin = time.time()
    t_last = t_begin

    try:
        for epoch in range(start_epoch, math.ceil(total_steps / updates_per_epoch) + 1):
            if finished:
                break
            sampler.set_epoch(epoch)
            for bi, batch in enumerate(train_loader):
                if epoch == start_epoch and bi < start_batch:
                    continue
                if bi >= updates_per_epoch * grad_accum:
                    break

                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                if pass_mm_types:
                    batch["mm_token_type_ids"] = (batch["input_ids"] == IMAGE_PAD_ID).long()
                sync = (bi + 1) % grad_accum == 0
                ctx = contextlib.nullcontext() if (sync or world == 1) else model.no_sync()

                with ctx:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outputs = model(**batch, use_cache=False)
                        loss, metrics = spatial_loss(
                            outputs.logits,
                            labels,
                            ce_weight=float(cfg.get("ce_weight", 1.0)),
                            ncce_weight=float(cfg.get("ncce_weight", 1.0)),
                            radius=int(cfg.get("radius", 5)),
                        )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at step {step}")
                    (loss / grad_accum).backward()

                stats += torch.tensor(
                    [float(loss.detach()), float(metrics["ce"]), float(metrics["ncce"]), metrics["supervised_tokens"], 1.0],
                    device=device,
                    dtype=torch.float64,
                )
                del outputs, loss, batch, labels

                if not sync:
                    continue

                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient norm at step {step}")

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if world > 1:
                    dist.all_reduce(stats)
                mean_loss = float(stats[0] / stats[4])
                mean_ce = float(stats[1] / stats[4])
                mean_ncce = float(stats[2] / stats[4])
                lr = scheduler.get_last_lr()[0]
                dt = time.time() - t_last

                if rank == 0:
                    rec = {
                        "step": step,
                        "epoch": round(epoch + (bi + 1) / len(train_loader), 4),
                        "loss": mean_loss,
                        "ce": mean_ce,
                        "ncce": mean_ncce,
                        "lr": lr,
                        "grad_norm": float(grad_norm),
                        "seconds": round(dt, 3),
                    }
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                    if step % log_every == 0 or step == 1 or step >= total_steps:
                        print(
                            f"step {step}/{total_steps} | loss={mean_loss:.4f} ce={mean_ce:.4f} "
                            f"ncce={mean_ncce:.4f} | lr={lr:.2e} | {dt:.2f}s/step",
                            flush=True,
                        )

                stats.zero_()
                t_last = time.time()

                if (save_every > 0 and step % save_every == 0) or step >= total_steps:
                    save_checkpoint(raw_model, optimizer, scheduler, outdir, step, epoch, bi + 1, rank, world)

                if val_loader is not None and eval_every > 0 and step % eval_every == 0 and step < total_steps:
                    val_metrics = evaluate(raw_model, val_loader, device, cfg, pass_mm_types=pass_mm_types)
                    if rank == 0:
                        print(
                            f"[val step {step}] loss={val_metrics['loss']:.4f} "
                            f"ce={val_metrics['ce']:.4f} ncce={val_metrics['ncce']:.4f}",
                            flush=True,
                        )

                if step >= total_steps:
                    finished = True
                    break

        if val_loader is not None:
            val_metrics = evaluate(raw_model, val_loader, device, cfg, pass_mm_types=pass_mm_types)
            if rank == 0:
                (outdir / "validation.json").write_text(json.dumps(val_metrics, indent=2) + "\n", encoding="utf-8")
                print(
                    f"[final val step {step}] loss={val_metrics['loss']:.4f} "
                    f"ce={val_metrics['ce']:.4f} ncce={val_metrics['ncce']:.4f}",
                    flush=True,
                )

        if rank == 0:
            print(f"Training complete ({step} steps in {time.time() - t_begin:.1f}s).", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
