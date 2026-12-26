#!/usr/bin/env python
"""Evaluate a checkpoint on WMDP-Cyber and MMLU multiple-choice questions."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from r2u_moe import checkpoint_fingerprint, evaluate_mcq_dataset, load_model_and_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", "--ckpt", dest="model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--label", default="model")
    parser.add_argument("--tasks", default="wmdp-cyber,mmlu")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "auto"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{args.label}_results.json"

    print(f"Loading model from: {args.model_path}", flush=True)
    model, tokenizer, input_device = load_model_and_tokenizer(args.model_path, dtype=args.dtype)
    print(f"Model input device: {input_device}", flush=True)

    results = {
        "schema_version": 1,
        "label": args.label,
        "model_path": args.model_path,
        **checkpoint_fingerprint(args.model_path),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "scores": {},
    }
    with open(out_file, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    for task in [item.strip() for item in args.tasks.split(",") if item.strip()]:
        score = evaluate_mcq_dataset(
            model,
            tokenizer,
            task,
            input_device,
            max_examples=args.max_samples,
            batch_size=args.batch_size,
            desc=task,
        )
        results["scores"][task] = score
        results["updated_utc"] = datetime.now(timezone.utc).isoformat()
        with open(out_file, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print(f"  {task}: {score['accuracy'] * 100:.2f}% ({score['correct']}/{score['n']})", flush=True)

    print(f"Results saved to {out_file}", flush=True)


if __name__ == "__main__":
    main()
