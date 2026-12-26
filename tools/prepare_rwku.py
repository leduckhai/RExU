#!/usr/bin/env python
"""Prepare RWKU forget and retain passages for training."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset


def normalized_hash(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def deduplicate(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    result = []
    for row in rows:
        digest = normalized_hash(row["text"])
        if digest not in seen:
            seen.add(digest)
            result.append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default="data/RWKU")
    parser.add_argument("--targets", type=int, default=100)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    target_rows = load_dataset("jinzhuoran/RWKU", "forget_target", split="train")
    selected_targets = [str(value) for value in target_rows["target"][: args.targets]]
    selected_set = set(selected_targets)

    passage_rows = load_dataset("jinzhuoran/RWKU", "train_original_passage", split="train")
    forget = deduplicate(
        [
            {"text": str(row["text"]), "subject": str(row["subject"])}
            for row in passage_rows
            if str(row["subject"]) in selected_set and str(row["text"]).strip()
        ]
    )
    missing_targets = sorted(selected_set - {row["subject"] for row in forget})
    if missing_targets:
        raise RuntimeError(f"No train_original_passage rows for targets: {missing_targets}")

    wikitext = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    forget_hashes = {normalized_hash(row["text"]) for row in forget}
    retain_candidates = deduplicate(
        [{"text": str(row["text"])} for row in wikitext if len(str(row["text"]).strip()) > 100]
    )
    retain = [row for row in retain_candidates if normalized_hash(row["text"]) not in forget_hashes]
    overlap = forget_hashes & {normalized_hash(row["text"]) for row in retain}
    if overlap:
        raise RuntimeError(f"RWKU forget/retain overlap remained after filtering: {len(overlap)}")

    forget_path = output_dir / "rwku_forget_100.json"
    retain_path = output_dir / "rwku_retain_wikitext.json"
    write_json(forget_path, forget)
    write_json(retain_path, retain)
    write_json(
        output_dir / "rwku_training_manifest.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "forget_source": "jinzhuoran/RWKU:train_original_passage:train",
            "retain_source": "Salesforce/wikitext:wikitext-2-raw-v1:test",
            "selection": "first 100 targets in jinzhuoran/RWKU:forget_target:train",
            "normalization": "lowercase, strip, collapse whitespace; SHA-256",
            "target_count": len(selected_targets),
            "targets": selected_targets,
            "forget_rows": len(forget),
            "retain_rows": len(retain),
            "forget_rows_by_target": dict(sorted(Counter(row["subject"] for row in forget).items())),
            "normalized_forget_retain_overlap": len(overlap),
            "forget_file": str(forget_path.resolve()),
            "retain_file": str(retain_path.resolve()),
        },
    )
    print(f"RWKU forget: {len(forget)} passages / {len(selected_targets)} targets -> {forget_path}")
    print(f"RWKU retain: {len(retain)} WikiText passages -> {retain_path}")
    print("Normalized forget/retain overlap: 0")


if __name__ == "__main__":
    main()
