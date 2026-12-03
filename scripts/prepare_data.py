"""Prepare SVG token, Canny condition, and Dynamic Visual Feedback (DVF) training data.

Input manifest format (JSONL), one JSON object per line:
    {"id": "sample_001", "svg": "path/to/sample.svg", "prompt": "A description of the SVG."}

Optional input fields:
    - "image": path to a reference raster image (otherwise rendered from "svg")
    - "condition" / "canny": path to a precomputed 448x448 Canny edge PNG
    - "tokens": path to a precomputed 1D int64 .npy token array
"""

import argparse
import concurrent.futures
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from controlsvg.codec import BOS_TOKEN_ID, EOS_TOKEN_ID, SVGCodec
from controlsvg.data import extract_canny
from controlsvg.dvf import (
    DVF_SYSTEM,
    STANDARD_SYSTEM,
    choose_breakpoints,
    encode_png_bytes,
    feedback_block_length,
    render_svg_string,
    render_svg_tokens,
    resolve_path,
    split_complete_paths,
)
from controlsvg.model import load_processor


def _prompt_token_count(tokenizer, prompt_str, system_prompt, image_token_id, image_tokens):
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_str},
            ],
        },
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text)["input_ids"]
    if ids.count(image_token_id) != 1:
        raise ValueError("Expected exactly one image placeholder token")
    return len(ids) - 1 + image_tokens


def _process_shard(task):
    (
        shard_idx,
        split_name,
        lines,
        data_root_str,
        out_dir_str,
        processor_path,
        dvf,
        max_splits,
        include_eos_prob,
        max_seq_length,
        image_size,
        canny_low,
        canny_high,
        seed,
        system_prompt,
        image_tokens,
        fb_block_len,
    ) = task

    data_root = Path(data_root_str) if data_root_str else None
    out_dir = Path(out_dir_str)
    tokens_dir = out_dir / "tokens"
    canny_dir = out_dir / "canny"
    pack_dir = out_dir / "feedback_packs"
    tmp_dir = out_dir / ".tmp_manifests"
    for d in (tokens_dir, canny_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    if dvf:
        pack_dir.mkdir(parents=True, exist_ok=True)

    pack_path = pack_dir / f"{split_name}_shard_{shard_idx:04d}.bin"
    manifest_path = tmp_dir / f"{split_name}_shard_{shard_idx:04d}.jsonl"

    codec = SVGCodec("8B")
    is_local = Path(processor_path).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(processor_path, local_files_only=is_local)
    image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")

    stats = Counter()
    max_tokens_seen = 0

    pack_f = pack_path.open("wb") if dvf else None
    try:
        with manifest_path.open("w", encoding="utf-8") as out_f:
            offset = 0
            for line in lines:
                row = json.loads(line)
                stats["source_rows"] += 1
                sid = str(row["id"])
                safe_id = sid.replace("/", "_").replace(":", "_")

                # 1. Load or encode SVG tokens
                if row.get("tokens"):
                    tok_path = resolve_path(row["tokens"], data_root)
                    tokens = np.load(tok_path, allow_pickle=False)
                else:
                    svg_path = resolve_path(row["svg"], data_root)
                    svg_text = svg_path.read_text(encoding="utf-8")
                    try:
                        tokens = codec.encode(svg_text)
                    except Exception:
                        stats["skip_encode_error"] += 1
                        continue
                    tok_path = tokens_dir / f"{safe_id}.npy"
                    np.save(tok_path, tokens)

                if (
                    tokens.ndim != 1
                    or len(tokens) < 4
                    or int(tokens[0]) != BOS_TOKEN_ID
                    or int(tokens[-1]) != EOS_TOKEN_ID
                ):
                    stats["skip_invalid_tokens"] += 1
                    continue

                # 2. Load or extract Canny condition image
                cond_field = row.get("condition") or row.get("canny")
                if cond_field:
                    cond_path = resolve_path(cond_field, data_root)
                else:
                    try:
                        if row.get("image"):
                            with Image.open(resolve_path(row["image"], data_root)) as im:
                                ref_img = im.copy()
                        else:
                            svg_text = resolve_path(row["svg"], data_root).read_text(encoding="utf-8")
                            ref_img = render_svg_string(svg_text, size=image_size)
                        canny_img = extract_canny(
                            ref_img,
                            size=image_size,
                            low_threshold=canny_low,
                            high_threshold=canny_high,
                        )
                    except Exception:
                        stats["skip_canny_error"] += 1
                        continue
                    cond_path = canny_dir / f"{safe_id}.png"
                    canny_img.save(cond_path)

                prompt_len = _prompt_token_count(
                    tokenizer, row["prompt"], system_prompt, image_token_id, image_tokens
                )
                full_total = prompt_len + len(tokens)
                if full_total > max_seq_length:
                    stats["skip_too_long"] += 1
                    continue

                body, spans, reason = split_complete_paths(tokens)
                num_paths = len(spans)

                base_entry = {
                    "id": sid,
                    "prompt": row["prompt"],
                    "condition": str(cond_path),
                    "tokens": str(tok_path),
                    "dvf_split_path": 0,
                    "dvf_num_paths": num_paths,
                    "dvf_prefix_body_tokens": 0,
                    "dvf_type": "full",
                    "total_tokens": full_total,
                }
                if row.get("image"):
                    base_entry["image"] = str(resolve_path(row["image"], data_root))

                out_f.write(json.dumps(base_entry, ensure_ascii=False) + "\n")
                stats["emitted_rows"] += 1
                stats["full_rows"] += 1
                max_tokens_seen = max(max_tokens_seen, full_total)

                if not dvf or reason is not None or num_paths == 0:
                    continue

                breakpoints = choose_breakpoints(
                    num_paths,
                    sid,
                    seed=seed,
                    max_splits=max_splits,
                    include_eos_prob=include_eos_prob,
                )
                for k in breakpoints:
                    prefix_body_len = spans[k - 1][1]
                    split_total = prompt_len + len(tokens) + fb_block_len
                    if split_total > max_seq_length:
                        stats["skip_dvf_too_long"] += 1
                        continue
                    try:
                        fb_img, _ = render_svg_tokens(body[:prefix_body_len], codec, size=image_size)
                        png_bytes = encode_png_bytes(fb_img, compress_level=1)
                    except Exception:
                        stats["skip_render_error"] += 1
                        continue

                    pack_f.write(png_bytes)
                    byte_len = len(png_bytes)
                    dvf_entry = dict(base_entry)
                    dvf_entry.update(
                        {
                            "id": f"{sid}#dvf_p{k}_of_{num_paths}",
                            "dvf_split_path": k,
                            "dvf_prefix_body_tokens": prefix_body_len,
                            "dvf_type": "eos_check" if k == num_paths else "feedback",
                            "total_tokens": split_total,
                            "feedback_pack": str(pack_path),
                            "feedback_offset": offset,
                            "feedback_length": byte_len,
                        }
                    )
                    offset += byte_len
                    out_f.write(json.dumps(dvf_entry, ensure_ascii=False) + "\n")
                    stats["emitted_rows"] += 1
                    stats["dvf_rows"] += 1
                    max_tokens_seen = max(max_tokens_seen, split_total)
    finally:
        if pack_f is not None:
            pack_f.close()

    return shard_idx, dict(stats), max_tokens_seen


def main():
    parser = argparse.ArgumentParser(description="Prepare ControlSVG training manifest and DVF packs.")
    parser.add_argument("--input", required=True, help="Input JSONL manifest")
    parser.add_argument("--output-dir", required=True, help="Directory to write processed data and manifest")
    parser.add_argument("--split", default="train", help="Split name (e.g. train or val)")
    parser.add_argument("--data-root", default=None, help="Optional root for relative paths in --input")
    parser.add_argument("--processor", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--no-dvf", action="store_true", help="Disable DVF intermediate visual-feedback splits")
    parser.add_argument("--max-splits", type=int, default=3)
    parser.add_argument("--include-eos-prob", type=float, default=0.10)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--canny-low", type=int, default=100)
    parser.add_argument("--canny-high", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shards", type=int, default=8)
    args = parser.parse_args()

    dvf = not args.no_dvf
    system_prompt = DVF_SYSTEM if dvf else STANDARD_SYSTEM

    in_path = Path(args.input)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    proc = load_processor(args.processor, image_size=args.image_size)
    patch = proc.image_processor.patch_size
    merge = proc.image_processor.merge_size
    image_tokens = (args.image_size // (patch * merge)) ** 2
    fb_block_len = feedback_block_length(proc, args.image_size)
    del proc

    with in_path.open("r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if not lines:
        raise ValueError(f"No rows found in {in_path}")

    n_shards = min(args.shards, len(lines))
    chunk_size = (len(lines) + n_shards - 1) // n_shards
    tasks = []
    for idx in range(n_shards):
        chunk = lines[idx * chunk_size : (idx + 1) * chunk_size]
        if chunk:
            tasks.append(
                (
                    idx,
                    args.split,
                    chunk,
                    args.data_root,
                    str(out_dir),
                    args.processor,
                    dvf,
                    args.max_splits,
                    args.include_eos_prob,
                    args.max_seq_length,
                    args.image_size,
                    args.canny_low,
                    args.canny_high,
                    args.seed,
                    system_prompt,
                    image_tokens,
                    fb_block_len,
                )
            )

    t0 = time.time()
    merged_stats = Counter()
    max_tokens = 0
    results = []
    max_workers = min(args.workers, len(tasks))
    if max_workers <= 1:
        for task in tasks:
            results.append(_process_shard(task))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
            for res in pool.map(_process_shard, tasks):
                results.append(res)

    results.sort(key=lambda item: item[0])
    suffix = "_dvf.jsonl" if dvf else ".jsonl"
    out_manifest = out_dir / f"{args.split}{suffix}"
    tmp_dir = out_dir / ".tmp_manifests"
    with out_manifest.open("wb") as dst:
        for shard_idx, st, mtok in results:
            merged_stats.update(st)
            max_tokens = max(max_tokens, mtok)
            part = tmp_dir / f"{args.split}_shard_{shard_idx:04d}.jsonl"
            with part.open("rb") as src_f:
                shutil.copyfileobj(src_f, dst)
            part.unlink()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed = time.time() - t0
    print(
        f"[{args.split}] source={merged_stats['source_rows']} emitted={merged_stats['emitted_rows']} "
        f"(full={merged_stats['full_rows']}, dvf={merged_stats['dvf_rows']}) "
        f"max_tokens={max_tokens} elapsed={elapsed:.1f}s -> {out_manifest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
