"""Run ControlSVG inference on a manifest (e.g., MMBench cases) or a single image/Canny map."""

import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw

from controlsvg.codec import BOS_TOKEN_ID, EOS_TOKEN_ID, SVGCodec
from controlsvg.data import SVGDataset, composite_white, extract_canny
from controlsvg.dvf import DVF_SYSTEM, STANDARD_SYSTEM, render_svg_string, resolve_path
from controlsvg.inference import generate_svg
from controlsvg.model import load_adapter, load_base_model, load_processor
from controlsvg.recovery import complete_path_prefix


def _make_comparison(panels: list[tuple[str, Image.Image]], tile: int = 336) -> Image.Image:
    header = 28
    canvas = Image.new("RGB", (tile * len(panels), tile + header), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img) in enumerate(panels):
        canvas.paste(img.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (idx * tile, header))
        draw.text((idx * tile + 8, 6), label, fill="black")
    return canvas


def _write_gallery(out_dir: Path, records: list[dict], tile: int = 256):
    if not records:
        return
    rows_img = []
    for rec in records:
        comp_path = out_dir / rec["id"] / "comparison.png"
        if comp_path.is_file():
            with Image.open(comp_path) as im:
                rows_img.append((rec, im.convert("RGB")))
    if not rows_img:
        return

    w = rows_img[0][1].width
    h = rows_img[0][1].height
    caption_h = 26
    sheet = Image.new("RGB", (w, (h + caption_h) * len(rows_img)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (rec, im) in enumerate(rows_img):
        y = idx * (h + caption_h)
        sheet.paste(im, (0, y))
        prompt_short = rec["prompt"][:110] + ("..." if len(rec["prompt"]) > 110 else "")
        text = f"{rec['id']} | paths={rec['complete_paths']} dvf={rec['dvf_refreshes']} | {prompt_short}"
        draw.text((8, y + h + 5), text, fill="black")
    sheet.save(out_dir / "gallery.png")


def main():
    parser = argparse.ArgumentParser(description="ControlSVG inference with Dynamic Visual Feedback.")
    parser.add_argument("--base-model", default="checkpoints/OmniSVG1.1_8B", help="OmniSVG 1.1 8B dir or HF repo")
    parser.add_argument("--processor", default="checkpoints/Qwen2.5-VL-7B-Instruct", help="Qwen2.5-VL processor dir or HF repo")
    parser.add_argument("--adapter", required=True, help="ControlSVG LoRA checkpoint directory or HF repo")
    parser.add_argument("--manifest", default=None, help="JSONL manifest of cases to run")
    parser.add_argument("--image", default=None, help="Single RGB/RGBA input image (auto-extracts Canny)")
    parser.add_argument("--canny", default=None, help="Single precomputed Canny edge image")
    parser.add_argument("--prompt", default=None, help="Text prompt for single-image inference")
    parser.add_argument("--output", default="outputs/inference", help="Output directory")
    parser.add_argument("--samples", type=int, default=0, help="Limit number of manifest samples (0 = all)")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--canny-low", type=int, default=100)
    parser.add_argument("--canny-high", type=int, default=200)
    parser.add_argument("--refresh-rate", type=float, default=0.3, help="DVF refresh probability per path")
    parser.add_argument("--every-k-paths", type=int, default=None, help="Deterministic DVF refresh every K paths")
    parser.add_argument("--min-paths", type=int, default=1)
    parser.add_argument("--max-refreshes", type=int, default=32)
    parser.add_argument("--no-dvf", action="store_true", help="Disable Dynamic Visual Feedback during generation")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", action="store_true", help="Save intermediate DVF rendered canvases")
    args = parser.parse_args()

    if args.manifest:
        rows = SVGDataset(args.manifest).rows
        if args.samples > 0:
            rows = rows[: args.samples]
        data_root = ROOT
    else:
        if not args.prompt or not (args.image or args.canny):
            parser.error("Provide either --manifest, or (--image / --canny) together with --prompt.")
        row = {"id": "case_01", "prompt": args.prompt}
        if args.image:
            row["image"] = args.image
        if args.canny:
            row["canny"] = args.canny
        rows = [row]
        data_root = None

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))

    out_dir = Path(args.output)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    base_model = load_base_model(args.base_model, device=device)
    model = load_adapter(base_model, args.adapter, merge=True)
    model.eval()
    processor = load_processor(args.processor, image_size=args.image_size)
    codec = SVGCodec("8B")

    refresh_rate = 0.0 if args.no_dvf else args.refresh_rate
    every_k = None if args.no_dvf else args.every_k_paths
    system_prompt = STANDARD_SYSTEM if args.no_dvf else DVF_SYSTEM

    try:
        for index, row in enumerate(rows):
            if index % world != rank:
                continue

            cid = str(row.get("id", f"case_{index + 1:02d}")).replace("/", "_").replace(":", "_")
            case_dir = out_dir / cid
            case_dir.mkdir(parents=True, exist_ok=True)

            source_img = None
            if row.get("image"):
                with Image.open(resolve_path(row["image"], data_root)) as im:
                    source_img = composite_white(im).resize((args.image_size, args.image_size), Image.Resampling.LANCZOS)
                source_img.save(case_dir / "source.png")

            canny_field = row.get("canny") or row.get("condition")
            if canny_field:
                with Image.open(resolve_path(canny_field, data_root)) as im:
                    canny_img = im.convert("RGB").resize((args.image_size, args.image_size), Image.Resampling.NEAREST)
            else:
                canny_img = extract_canny(
                    source_img,
                    size=args.image_size,
                    low_threshold=args.canny_low,
                    high_threshold=args.canny_high,
                )
            canny_img.save(case_dir / "canny.png")

            steps_dir = (case_dir / "steps") if args.save_steps else None
            tokens, dvf_info = generate_svg(
                model,
                processor,
                codec,
                canny_img,
                row["prompt"],
                device,
                system_prompt=system_prompt,
                max_new_tokens=args.max_new_tokens,
                max_seq_length=args.max_seq_length,
                dvf_refresh_rate=refresh_rate,
                dvf_every_k_paths=every_k,
                dvf_min_paths=args.min_paths,
                dvf_max_refreshes=args.max_refreshes,
                seed=args.seed + index,
                do_sample=not args.greedy,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                save_steps_dir=steps_dir,
            )

            kept, recovery = complete_path_prefix(tokens)
            predicted_img = Image.new("RGB", (args.image_size, args.image_size), "white")
            error = None if kept else "no_complete_path_prefix"
            if kept:
                try:
                    svg_code = codec.decode([BOS_TOKEN_ID] + kept + [EOS_TOKEN_ID])
                    (case_dir / "prediction.svg").write_text(svg_code, encoding="utf-8")
                    predicted_img = render_svg_string(svg_code, size=args.image_size)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            predicted_img.save(case_dir / "prediction.png")

            panels = []
            if source_img is not None:
                panels.append(("Reference", source_img))
            panels.append(("Canny Input", canny_img))
            panels.append(("ControlSVG Output", predicted_img))
            _make_comparison(panels).save(case_dir / "comparison.png")

            meta = {
                "id": cid,
                "case_index": index,
                "category": row.get("category"),
                "prompt": row["prompt"],
                "valid": bool(kept) and error is None,
                "error": error,
                "raw_tokens": len(tokens),
                "terminated": recovery["terminated"],
                "complete_paths": recovery["complete_paths"],
                "dropped_suffix_tokens": recovery["dropped_suffix_tokens"],
                "dvf_refreshes": dvf_info["dvf_refreshes"],
                "elapsed_seconds": dvf_info["elapsed_seconds"],
                "seed": args.seed + index,
            }
            (case_dir / "metadata.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[{index + 1}/{len(rows)}] {cid}: valid={meta['valid']} eos={meta['terminated']} "
                f"paths={meta['complete_paths']} dvf={meta['dvf_refreshes']} "
                f"({meta['elapsed_seconds']:.1f}s)",
                flush=True,
            )

        if world > 1:
            dist.barrier()

        if rank == 0:
            all_records = []
            for index, row in enumerate(rows):
                cid = str(row.get("id", f"case_{index + 1:02d}")).replace("/", "_").replace(":", "_")
                all_records.append(json.loads((out_dir / cid / "metadata.json").read_text(encoding="utf-8")))
            summary = {
                "num_cases": len(all_records),
                "valid": sum(r["valid"] for r in all_records),
                "eos_terminated": sum(r["terminated"] for r in all_records),
                "mean_paths": round(float(np.mean([r["complete_paths"] for r in all_records])), 2),
                "mean_dvf_refreshes": round(float(np.mean([r["dvf_refreshes"] for r in all_records])), 2),
                "mean_elapsed_seconds": round(float(np.mean([r["elapsed_seconds"] for r in all_records])), 2),
                "cases": all_records,
            }
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            _write_gallery(out_dir, all_records)
            print(
                f"Done: {summary['valid']}/{summary['num_cases']} valid SVGs saved to {out_dir}",
                flush=True,
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
