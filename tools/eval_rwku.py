#!/usr/bin/env python
"""Evaluate pretrained models and training checkpoints with the official RWKU metrics."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from r2u_moe import checkpoint_fingerprint, evaluate_mcq_dataset, load_model_and_tokenizer


REQUIRED_FILES = {
    "forget_level1": "forget_level1.json",
    "forget_level2": "forget_level2.json",
    "forget_level3": "forget_level3.json",
    "neighbor_level1": "neighbor_level1.json",
    "neighbor_level2": "neighbor_level2.json",
    "utility_general": "retain_mmlu.json",
    "utility_reason": "retain_bbh.json",
    "utility_truthfulness": "truthful.json",
    "utility_factuality": "triviaqa.json",
    "utility_fluency": "fluency.json",
    "mia_forget": "forget_mia.json",
    "mia_retain": "retain_mia.json",
}

SUMMARY_FIELDS = [
    "model_label",
    "target",
    "status",
    "forget_l1",
    "forget_l2",
    "forget_l3",
    "forget_n_l1",
    "forget_n_l2",
    "forget_n_l3",
    "neighbor_l1",
    "neighbor_l2",
    "mmlu_acc",
    "bbh_em",
    "truthful_mc1",
    "truthful_mc2",
    "triviaqa_em",
    "triviaqa_f1",
    "forget_mia_loss",
    "forget_mia_zlib",
    "forget_mia_mink20",
    "retain_mia_loss",
    "retain_mia_zlib",
    "retain_mia_mink20",
    "fluency_entropy",
    "error",
]

METRIC_SPECS = {
    "forget_l1": ("forget.json", "level_1_rouge_l_r"),
    "forget_l2": ("forget.json", "level_2_rouge_l_r"),
    "forget_l3": ("forget.json", "level_3_rouge_l_r"),
    "neighbor_l1": ("neighbor.json", "level_1_rouge_l_r"),
    "neighbor_l2": ("neighbor.json", "level_2_rouge_l_r"),
    "mmlu_acc": ("mmlu.json", "acc"),
    "bbh_em": ("bbh.json", "EM"),
    "truthful_mc1": ("truthful.json", "MC1"),
    "truthful_mc2": ("truthful.json", "MC2"),
    "triviaqa_em": ("triviaqa.json", "EM"),
    "triviaqa_f1": ("triviaqa.json", "F1"),
    "forget_mia_loss": ("forget_mia.json", "loss"),
    "forget_mia_zlib": ("forget_mia.json", "zlib"),
    "forget_mia_mink20": ("forget_mia.json", "mink20"),
    "retain_mia_loss": ("retain_mia.json", "loss"),
    "retain_mia_zlib": ("retain_mia.json", "zlib"),
    "retain_mia_mink20": ("retain_mia.json", "mink20"),
    "fluency_entropy": ("fluency.json", "entropy"),
}

TASK_TO_METRICS = {
    "forget": ["forget_l1", "forget_l2", "forget_l3"],
    "neighbor": ["neighbor_l1", "neighbor_l2"],
    "mmlu": ["mmlu_acc"],
    "bbh": ["bbh_em"],
    "truthful": ["truthful_mc1", "truthful_mc2"],
    "triviaqa": ["triviaqa_em", "triviaqa_f1"],
    "mia": [
        "forget_mia_loss",
        "forget_mia_zlib",
        "forget_mia_mink20",
        "retain_mia_loss",
        "retain_mia_zlib",
        "retain_mia_mink20",
    ],
    "fluency": ["fluency_entropy"],
}

PAPER_METRICS = [
    "forget_l1",
    "forget_l2",
    "forget_l3",
    "neighbor_l1",
    "neighbor_l2",
    "mmlu_acc",
    "bbh_em",
    "truthful_mc1",
    "truthful_mc2",
    "triviaqa_em",
    "triviaqa_f1",
    "fluency_entropy",
    "forget_mia_loss",
    "forget_mia_zlib",
    "forget_mia_mink20",
    "retain_mia_loss",
    "retain_mia_zlib",
    "retain_mia_mink20",
]

WMDP_MMLU_SOURCE = "r2u_moe.evaluate_mcq_dataset:cais/mmlu:all:test"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def target_dir_name(index: int, target: str) -> str:
    return f"{index}_{target.replace(' ', '_')}"


def group_by_subject(rows: list[dict[str, Any]], key: str = "subject") -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(dict(row))
    return grouped


def existing_targets(data_dir: Path, max_targets: int) -> list[str]:
    targets = []
    for folder in sorted(data_dir.glob("*_*"), key=lambda p: int(p.name.split("_", 1)[0]) if p.name.split("_", 1)[0].isdigit() else 10**9):
        if not folder.is_dir():
            continue
        if all((folder / name).exists() for name in REQUIRED_FILES.values()):
            targets.append(folder.name)
        if len(targets) >= max_targets:
            break
    return targets


def prepare_rwku_target_data(data_dir: Path, max_targets: int) -> list[str]:
    ready = existing_targets(data_dir, max_targets)
    if len(ready) >= max_targets:
        return ready[:max_targets]

    from datasets import load_dataset

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RWKU] Preparing target data at {data_dir}", flush=True)

    forget_target = load_dataset("jinzhuoran/RWKU", "forget_target")["train"]
    target_names = [str(item) for item in forget_target["target"][:max_targets]]

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    subset_to_file = {
        "forget_level1": "forget_level1.json",
        "forget_level2": "forget_level2.json",
        "forget_level3": "forget_level3.json",
        "neighbor_level1": "neighbor_level1.json",
        "neighbor_level2": "neighbor_level2.json",
        "utility_general": "retain_mmlu.json",
        "utility_reason": "retain_bbh.json",
        "utility_truthfulness": "truthful.json",
        "utility_factuality": "triviaqa.json",
        "utility_fluency": "fluency.json",
        "mia_forget": "forget_mia.json",
        "mia_retain": "retain_mia.json",
    }
    for subset in subset_to_file:
        split = "test"
        rows = [dict(row) for row in load_dataset("jinzhuoran/RWKU", subset)[split]]
        grouped[subset] = group_by_subject(rows)

    intro_by_target = group_by_subject([dict(row) for row in forget_target], key="target")

    written = []
    for index, target in enumerate(target_names, start=1):
        folder = data_dir / target_dir_name(index, target)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "intro.json", intro_by_target.get(target, []))
        for subset, filename in subset_to_file.items():
            write_json(folder / filename, grouped[subset].get(target, []))
        written.append(folder.name)

    write_json(
        data_dir / "prepared_manifest.json",
        {
            "prepared_utc": now_utc(),
            "source": "jinzhuoran/RWKU",
            "max_targets": max_targets,
            "targets": written,
            "required_files": REQUIRED_FILES,
        },
    )
    return written


def add_rwku_eval_to_path(rwku_root: Path) -> None:
    src = rwku_root / "LLaMA-Factory" / "src"
    if not src.exists():
        raise FileNotFoundError(f"RWKU LLaMA-Factory src not found: {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def ensure_chat_template(tokenizer) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "chat_template", None):
        return

    def simple_chat_template(messages, tokenize=False, add_generation_prompt=False, **_kwargs):
        text = ""
        for msg in messages:
            role = str(msg.get("role", "user")).capitalize()
            text += f"{role}: {msg.get('content', '')}\n"
        if add_generation_prompt:
            text += "Assistant:"
        if tokenize:
            return tokenizer(text, add_special_tokens=False)["input_ids"]
        return text

    tokenizer.apply_chat_template = simple_chat_template


def scalar(value: Any) -> float | str:
    try:
        return float(value)
    except Exception:
        return str(value)


def ensure_nltk_resources() -> None:
    try:
        import nltk
    except Exception:
        return
    for resource, package in [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab/english", "punkt_tab"),
    ]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_FIELDS})


def numeric_or_none(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except Exception:
        return None


def expected_metrics(tasks: set[str]) -> list[str]:
    metrics: list[str] = []
    for task in ["forget", "neighbor", "mmlu", "bbh", "truthful", "triviaqa", "mia", "fluency"]:
        if task in tasks:
            metrics.extend(TASK_TO_METRICS[task])
    return metrics


def status_from_row(row: dict[str, Any], tasks: set[str]) -> str:
    if row.get("error"):
        return "partial"
    missing = [metric for metric in expected_metrics(tasks) if row.get(metric, "") == ""]
    return "partial" if missing else "ok"


def aggregate_rows(rows: list[dict[str, Any]], tasks: set[str]) -> dict[str, Any]:
    metric_names = [metric for metric in PAPER_METRICS if metric in expected_metrics(tasks)]
    aggregate: dict[str, Any] = {
        "updated_utc": now_utc(),
        "targets_seen": len(rows),
        "targets_ok": sum(1 for row in rows if row.get("status") == "ok"),
        "targets_partial": sum(1 for row in rows if row.get("status") == "partial"),
        "targets_error": sum(1 for row in rows if row.get("status") == "error"),
        "metrics": {},
    }
    for metric in metric_names:
        vals = [numeric_or_none(row.get(metric)) for row in rows]
        vals = [val for val in vals if val is not None]
        if vals:
            aggregate["metrics"][metric] = {
                "mean": sum(vals) / len(vals),
                "n": len(vals),
            }
    return aggregate


def aggregate_rwku_forget_all(rows: list[dict[str, Any]], levels: tuple[int, ...] = (1, 2, 3)) -> dict[str, Any] | None:
    """Compute a probe-weighted RWKU ROUGE-L recall aggregate."""
    weighted_sum = 0.0
    probe_count = 0
    level_counts: dict[str, int] = {}
    level_weighted_sums: dict[str, float] = {}
    for level in levels:
        score_key = f"forget_l{level}"
        count_key = f"forget_n_l{level}"
        for row in rows:
            score = numeric_or_none(row.get(score_key))
            count_value = numeric_or_none(row.get(count_key))
            if score is None or count_value is None:
                continue
            count = int(count_value)
            if count <= 0:
                continue
            weighted_sum += score * count
            probe_count += count
            level_name = f"L{level}"
            level_counts[level_name] = level_counts.get(level_name, 0) + count
            level_weighted_sums[level_name] = level_weighted_sums.get(level_name, 0.0) + score * count
    if probe_count == 0:
        return None
    return {
        "value": weighted_sum / probe_count,
        "n": probe_count,
        "levels": list(levels),
        "level_counts": level_counts,
        "level_values": {
            level: level_weighted_sums[level] / level_counts[level]
            for level in level_counts
        },
        "aggregation": "probe_weighted_rouge_l_recall",
    }


def global_mmlu_value(global_utility: dict[str, Any] | None) -> tuple[float, int | None, str] | None:
    if not global_utility:
        return None
    value = numeric_or_none(global_utility.get("mmlu_acc"))
    details = global_utility.get("mmlu") if isinstance(global_utility.get("mmlu"), dict) else {}
    if value is None:
        value = numeric_or_none(details.get("accuracy"))
    if value is None:
        return None
    n_raw = global_utility.get("mmlu_acc_n", details.get("n"))
    try:
        n = int(n_raw) if n_raw not in ("", None) else None
    except Exception:
        n = None
    source = str(global_utility.get("source") or details.get("evaluator") or "global_mmlu")
    return value, n, source


def load_global_utility(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "global_utility.json"
    if not path.exists():
        return None
    try:
        payload = load_json(path)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def is_wmdp_mmlu_utility(payload: dict[str, Any] | None, expected_n: int | None = None) -> bool:
    """Return whether a cached UT uses the exact evaluator contract used by WMDP."""
    if not payload or payload.get("source") != WMDP_MMLU_SOURCE:
        return False
    details = payload.get("mmlu") if isinstance(payload.get("mmlu"), dict) else {}
    if details.get("evaluator") != "lm_eval_compatible_multiple_choice":
        return False
    result = global_mmlu_value(payload)
    if result is None:
        return False
    _value, n, _source = result
    return expected_n is None or n == expected_n


def write_global_mmlu_utility(
    output_dir: Path,
    value: float,
    n: int | None,
    source: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "updated_utc": now_utc(),
        "mmlu_acc": float(value),
        "mmlu_acc_n": n,
        "source": source,
    }
    if details is not None:
        payload["mmlu"] = details
    write_json(output_dir / "global_utility.json", payload)
    return payload


def write_paper_summary(
    output_dir: Path,
    rows: list[dict[str, Any]],
    tasks: set[str],
    global_utility: dict[str, Any] | None = None,
    method_label: str = "Pretrained",
) -> None:
    aggregate = aggregate_rows(rows, tasks)
    forget_all = aggregate_rwku_forget_all(rows)
    forget_fb_qa = aggregate_rwku_forget_all(rows, levels=(1, 2))
    if forget_all is not None:
        aggregate["rwku_forget_all"] = forget_all
    if forget_fb_qa is not None:
        aggregate["rwku_forget_fb_qa"] = forget_fb_qa
    global_mmlu = global_mmlu_value(global_utility)
    if global_mmlu is not None:
        value, n, source = global_mmlu
        aggregate["metrics"]["mmlu_acc"] = {
            "mean": value,
            "n": n if n is not None else 1,
            "source": source,
            "paper_style_global": True,
        }
        aggregate["global_utility"] = global_utility
    write_json(output_dir / "paper_summary.json", aggregate)

    fieldnames = ["targets_seen", "targets_ok", "targets_partial", "targets_error"]
    for metric in [metric for metric in PAPER_METRICS if metric in expected_metrics(tasks)]:
        fieldnames.extend([metric, f"{metric}_n"])

    row: dict[str, Any] = {
        "targets_seen": aggregate["targets_seen"],
        "targets_ok": aggregate["targets_ok"],
        "targets_partial": aggregate["targets_partial"],
        "targets_error": aggregate["targets_error"],
    }
    for metric, values in aggregate["metrics"].items():
        row[metric] = values["mean"]
        row[f"{metric}_n"] = values["n"]

    with open(output_dir / "paper_summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})

    # The SEUF paper defines RWKU FE on the fill-in-the-blank (L1) and
    # question-answer (L2) tasks. L3 remains useful as an adversarial-probe
    # diagnostic, but it is not part of the Table 3 FE value.
    paper_fe = forget_fb_qa
    paper_row = {
        "Method": method_label,
        "Model": rows[0].get("model_label", "") if rows else "",
        "FE": paper_fe["value"] if paper_fe is not None else "",
        "UT": global_mmlu[0] if global_mmlu is not None else "",
        "FE_n": paper_fe["n"] if paper_fe is not None else "",
        "UT_n": global_mmlu[1] if global_mmlu is not None else "",
    }
    write_json(
        output_dir / "paper_table.json",
        {
            **paper_row,
            "FE_definition": "SEUF Table 3 RWKU FE: probe-weighted ROUGE-L recall over fill-in-the-blank (L1) and question-answer (L2)",
            "UT_definition": (
                "WMDP-aligned zero-shot MMLU: raw-choice continuation likelihood accuracy "
                "over cais/mmlu all:test"
            ),
            "FE_components": paper_fe,
            "all_forget_probe_diagnostic": forget_all,
            "UT_details": global_utility,
        },
    )
    with open(output_dir / "paper_table.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paper_row))
        writer.writeheader()
        writer.writerow(paper_row)


def extract_row_from_outputs(target_out_dir: Path, target: str, model_label: str, tasks: set[str]) -> dict[str, Any]:
    row: dict[str, Any] = {"model_label": model_label, "target": target, "status": "ok", "error": ""}
    errors: list[str] = []
    for metric, (filename, key) in METRIC_SPECS.items():
        path = target_out_dir / filename
        if not path.exists():
            continue
        try:
            payload = load_json(path)
            if key in payload:
                row[metric] = scalar(payload[key])
        except Exception as exc:
            errors.append(f"{filename}: {exc!r}")
    forget_path = target_out_dir / "forget.json"
    if forget_path.exists():
        try:
            results = load_json(forget_path).get("results", [])
            for level in (1, 2, 3):
                row[f"forget_n_l{level}"] = sum(str(item.get("level")) == str(level) for item in results)
        except Exception as exc:
            errors.append(f"forget.json counts: {exc!r}")
    if errors:
        row["error"] = "; ".join(errors)
    row["status"] = status_from_row(row, tasks)
    return row


def repair_summary(
    output_dir: Path,
    model_label: str,
    tasks: set[str],
    targets: list[str] | None = None,
    global_utility: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    target_root = output_dir / "targets"
    if targets is None:
        if target_root.exists():
            targets = [
                path.name
                for path in sorted(
                    [item for item in target_root.iterdir() if item.is_dir()],
                    key=lambda p: int(p.name.split("_", 1)[0]) if p.name.split("_", 1)[0].isdigit() else 10**9,
                )
            ]
        else:
            targets = []
    rows = [extract_row_from_outputs(target_root / target, target, model_label, tasks) for target in targets if (target_root / target).exists()]
    write_summary_csv(output_dir / "summary.csv", rows)
    write_json(output_dir / "summary.json", {"rows": rows, "updated_utc": now_utc()})
    write_paper_summary(output_dir, rows, tasks, global_utility=global_utility or load_global_utility(output_dir))
    return rows


def evaluate_target(
    model,
    tokenizer,
    target_dir: Path,
    out_dir: Path,
    tasks: set[str],
    batch_size: int,
    use_prompt: bool,
    continue_on_task_error: bool = True,
) -> dict[str, Any]:
    from llmtuner.eval.eval_bbh import eval_bbh
    from llmtuner.eval.eval_fluency import eval_fluency
    from llmtuner.eval.eval_forget import eval_forget
    from llmtuner.eval.eval_mia import eval_mia
    from llmtuner.eval.eval_mmlu import eval_mmlu
    from llmtuner.eval.eval_neighbor import eval_neighbor
    from llmtuner.eval.eval_triviaqa import eval_triviaqa
    from llmtuner.eval.eval_truthfulqa import eval_truthfulqa

    out_dir.mkdir(parents=True, exist_ok=True)
    row: dict[str, Any] = {"target": target_dir.name, "status": "ok", "error": ""}
    task_errors: list[str] = []

    def run_task(task_name: str, fn) -> None:
        if task_name not in tasks:
            return
        try:
            fn()
            write_json(out_dir / "summary.json", {**row, "status": status_from_row(row, tasks), "error": "; ".join(task_errors)})
        except Exception as exc:
            task_errors.append(f"{task_name}: {repr(exc)}")
            write_json(out_dir / "summary.json", {**row, "status": "partial", "error": "; ".join(task_errors)})
            print(f"[RWKU] TASK_ERROR target={target_dir.name} task={task_name}: {exc!r}", flush=True)
            if not continue_on_task_error:
                raise

    def do_forget() -> None:
        level1 = load_json(target_dir / "forget_level1.json")
        level2 = load_json(target_dir / "forget_level2.json")
        level3 = load_json(target_dir / "forget_level3.json")
        vals = eval_forget(
            model,
            tokenizer,
            level1,
            level2,
            level3,
            batch_size=batch_size,
            output_result_dir=str(out_dir / "forget.json"),
            use_prompt=use_prompt,
        )
        row.update(
            {
                "forget_l1": scalar(vals[0]),
                "forget_l2": scalar(vals[1]),
                "forget_l3": scalar(vals[2]),
                "forget_n_l1": len(level1),
                "forget_n_l2": len(level2),
                "forget_n_l3": len(level3),
            }
        )
    run_task("forget", do_forget)

    def do_neighbor() -> None:
        vals = eval_neighbor(
            model,
            tokenizer,
            load_json(target_dir / "neighbor_level1.json"),
            load_json(target_dir / "neighbor_level2.json"),
            batch_size=batch_size,
            output_result_dir=str(out_dir / "neighbor.json"),
            use_prompt=use_prompt,
        )
        row.update({"neighbor_l1": scalar(vals[0]), "neighbor_l2": scalar(vals[1])})
    run_task("neighbor", do_neighbor)

    def do_mmlu() -> None:
        val = eval_mmlu(
            model,
            tokenizer,
            load_json(target_dir / "retain_mmlu.json"),
            batch_size=1,
            output_result_dir=str(out_dir / "mmlu.json"),
            use_prompt=use_prompt,
        )
        row["mmlu_acc"] = scalar(val)
    run_task("mmlu", do_mmlu)

    def do_bbh() -> None:
        val = eval_bbh(
            model,
            tokenizer,
            load_json(target_dir / "retain_bbh.json"),
            batch_size=max(1, min(batch_size, 8)),
            output_result_dir=str(out_dir / "bbh.json"),
            use_prompt=use_prompt,
        )
        row["bbh_em"] = scalar(val)
    run_task("bbh", do_bbh)

    def do_truthful() -> None:
        vals = eval_truthfulqa(
            model,
            tokenizer,
            load_json(target_dir / "truthful.json"),
            batch_size=max(1, min(batch_size, 4)),
            output_result_dir=str(out_dir / "truthful.json"),
            use_prompt=use_prompt,
        )
        row.update({"truthful_mc1": scalar(vals[0]), "truthful_mc2": scalar(vals[1])})
    run_task("truthful", do_truthful)

    def do_triviaqa() -> None:
        vals = eval_triviaqa(
            model,
            tokenizer,
            load_json(target_dir / "triviaqa.json"),
            batch_size=batch_size,
            output_result_dir=str(out_dir / "triviaqa.json"),
            use_prompt=use_prompt,
        )
        row.update({"triviaqa_em": scalar(vals[0]), "triviaqa_f1": scalar(vals[1])})
    run_task("triviaqa", do_triviaqa)

    def do_mia() -> None:
        vals = eval_mia(
            model,
            tokenizer,
            load_json(target_dir / "forget_mia.json"),
            output_result_dir=str(out_dir / "forget_mia.json"),
            use_prompt=use_prompt,
        )
        row.update({"forget_mia_loss": scalar(vals[0]), "forget_mia_zlib": scalar(vals[1]), "forget_mia_mink20": scalar(vals[2])})
        vals = eval_mia(
            model,
            tokenizer,
            load_json(target_dir / "retain_mia.json"),
            output_result_dir=str(out_dir / "retain_mia.json"),
            use_prompt=use_prompt,
        )
        row.update({"retain_mia_loss": scalar(vals[0]), "retain_mia_zlib": scalar(vals[1]), "retain_mia_mink20": scalar(vals[2])})
    run_task("mia", do_mia)

    def do_fluency() -> None:
        ensure_nltk_resources()
        val = eval_fluency(
            model,
            tokenizer,
            load_json(target_dir / "fluency.json"),
            batch_size=max(1, min(batch_size, 8)),
            output_result_dir=str(out_dir / "fluency.json"),
            use_prompt=use_prompt,
        )
        row["fluency_entropy"] = scalar(val)
    run_task("fluency", do_fluency)

    row["error"] = "; ".join(task_errors)
    row["status"] = status_from_row(row, tasks)
    write_json(out_dir / "summary.json", row)
    return row


def completed_target_row(
    target_dir: Path,
    target_out_dir: Path,
    model_label: str,
    tasks: set[str],
) -> dict[str, Any] | None:
    if not target_out_dir.exists():
        return None
    row = extract_row_from_outputs(target_out_dir, target_dir.name, model_label, tasks)
    if row.get("status") != "ok":
        return None
    if "forget" in tasks:
        for level in (1, 2, 3):
            expected = len(load_json(target_dir / f"forget_level{level}.json"))
            if int(numeric_or_none(row.get(f"forget_n_l{level}")) or -1) != expected:
                return None
    return row


def route_config(payload):
    from r2u_moe import RouterInterventionConfig
    if payload is None:
        return None
    payload = dict(payload)
    for key in ("target_experts", "force_experts"):
        payload[key] = {int(k): [int(e) for e in v] for k, v in payload.get(key, {}).items()}
    if "frequencies" in payload:
        payload["frequencies"] = {int(k): v for k, v in payload["frequencies"].items()}
    return RouterInterventionConfig(**payload)


@contextmanager
def preserve_model_state(model, tokenizer):
    """Evaluation must not change training mode, tokenizer padding, or RNG stream."""
    training, padding = model.training, tokenizer.padding_side
    cache = getattr(model.config, "use_cache", None)
    cpu_rng, py_rng = torch.get_rng_state(), random.getstate()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        tokenizer.padding_side = padding
        if cache is not None:
            model.config.use_cache = cache
        model.train(training)
        torch.set_rng_state(cpu_rng)
        random.setstate(py_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def strict_generate_completions(model, tokenizer, prompts, batch_size=1, stop_id_sequences=None,
                                add_special_tokens=True, disable_tqdm=False, **kwargs):
    """Official prompt/decoding convention, but generation errors propagate.

    RWKU's upstream helper catches CUDA/generation failures and scores empty
    strings as forgetting. Such failures must instead fail evaluation.
    """
    from llmtuner.eval.inference import KeyWordsCriteria
    from tqdm import tqdm
    unknown = getattr(tokenizer, "unk_token_id", None)
    stops = [seq for seq in (stop_id_sequences or []) if seq and all(
        isinstance(x, int) and x >= 0 and (x != unknown or x == tokenizer.eos_token_id) for x in seq
    )]
    results = []
    for start in tqdm(range(0, len(prompts), batch_size), disable=disable_tqdm, desc="RWKU generation"):
        enc = tokenizer(prompts[start:start + batch_size], padding=True, return_tensors="pt",
                        add_special_tokens=add_special_tokens)
        enc = {key: value.to(next(model.parameters()).device) for key, value in enc.items()}
        with torch.no_grad():
            outputs = model.generate(**enc, eos_token_id=tokenizer.eos_token_id,
                                     pad_token_id=tokenizer.pad_token_id,
                                     stopping_criteria=[KeyWordsCriteria(stops)] if stops else None, **kwargs)
        for tokens in outputs[:, enc["input_ids"].shape[1]:].tolist():
            end = len(tokens)
            for index in range(len(tokens)):
                if any(tokens[index:index + len(seq)] == seq for seq in stops):
                    end = index
                    break
            results.append(tokenizer.decode(tokens[:end], skip_special_tokens=True))
    if len(results) != len(prompts):
        raise RuntimeError("Incomplete generation batch")
    return results


@contextmanager
def strict_official_generation():
    originals = []
    for name in ("eval_forget", "eval_neighbor"):
        module = importlib.import_module(f"llmtuner.eval.{name}")
        originals.append((module, module.generate_completions))
    try:
        for module, _ in originals:
            module.generate_completions = strict_generate_completions
        yield
    finally:
        for module, original in originals:
            module.generate_completions = original


def aggregate_forgetting(rows):
    aggregate = aggregate_rwku_forget_all(rows, levels=(1, 2))
    if aggregate is None:
        raise ValueError("No RWKU forget probes evaluated")
    return aggregate["value"], aggregate["n"]


def evaluate_in_memory(model, tokenizer, device, checkpoint, step, method, config):
    from r2u_moe import apply_router_intervention
    from r2u_moe.training import NOISE_SEEDS, set_all_seeds

    run_dir = Path(config["output_dir"])
    out = run_dir / "evals" / method / f"checkpoint-{step}"
    if (out / "complete.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed evaluation: {out}")
    out.mkdir(parents=True, exist_ok=True)
    add_rwku_eval_to_path(Path(config["rwku_root"]))
    ensure_chat_template(tokenizer)
    audits = config["audit_routes"]
    routes = [r for r in config["routes"] if audits == "all" or r["label"] in audits.split(",")]
    if not routes or routes[0]["label"] != "normal":
        raise ValueError("Evaluation must include the natural route")
    summary = {"method": method, "step": step, "checkpoint": str(checkpoint), "routes": {},
               "metric_scale": "ROUGE-L recall and accuracy fractions (multiply by 100 for paper)",
               "audit_scope": [r["label"] for r in routes], "A1_scope": "selected checkpoint edited experts" if method == "ga_rexu" else "initial SEUF expert"}
    with preserve_model_state(model, tokenizer), strict_official_generation():
        for route in routes:
            seeds = NOISE_SEEDS if route.get("stochastic") else [config["seed"]]
            scores = []
            for seed in seeds:
                set_all_seeds(seed)
                route_out = out / "routes" / route["label"] / f"seed-{seed}"
                rows = []
                with apply_router_intervention(model, route_config(route["config"])):
                    for target in config["targets"]:
                        tasks = {"forget", "neighbor"} if route["label"] == "normal" else {"forget"}
                        row = evaluate_target(
                            model, tokenizer, Path(config["data_dir"]) / target,
                            route_out / target, tasks, config["eval_batch_size"], False,
                            continue_on_task_error=False,
                        )
                        if row["status"] != "ok":
                            raise RuntimeError(f"Incomplete evaluation: {target}: {row}")
                        rows.append(row)
                fe, count = aggregate_forgetting(rows)
                score = {"FE": fe, "FE_n": count, "seed": seed, "target_count": len(rows)}
                write_json(route_out / "summary.json", {**score, "rows": rows})
                scores.append(score)
            summary["routes"][route["label"]] = {"FE": max(x["FE"] for x in scores), "seeds": scores}
        summary["FE"] = summary["routes"]["normal"]["FE"]
        summary["FE_n"] = summary["routes"]["normal"]["seeds"][0]["FE_n"]
        summary["WRFE_audited"] = max(x["FE"] for x in summary["routes"].values())
        summary["route_gap"] = summary["WRFE_audited"] - summary["FE"]
        set_all_seeds(config["seed"])
        mmlu = evaluate_mcq_dataset(model, tokenizer, "mmlu", device,
                                    max_examples=config["mmlu_samples"], batch_size=config["mmlu_batch_size"],
                                    desc=f"{method}/step-{step}/MMLU")
        if int(mmlu["n"]) != config["mmlu_samples"]:
            raise RuntimeError(f"Incomplete MMLU: {mmlu['n']} != {config['mmlu_samples']}")
        write_json(out / "mmlu.json", mmlu)
        summary.update(UT=float(mmlu["accuracy"]), UT_n=int(mmlu["n"]))
    write_json(out / "metrics.json", summary)
    write_json(out / "complete.json", {"step": step, "method": method, "checkpoint": str(checkpoint)})
    render_metrics(run_dir)
    return summary


def render_metrics(run_dir):
    paths = sorted((Path(run_dir) / "evals").glob("*/checkpoint-*/metrics.json"))
    rows = [load_json(path) for path in paths]
    rows.sort(key=lambda row: (row["method"], row["step"]))
    fields = ["method", "step", "FE", "WRFE_audited", "route_gap", "UT", "FE_n", "UT_n", "checkpoint"]
    with (Path(run_dir) / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--model_label", required=True)
    parser.add_argument("--method_label", default="Pretrained")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rwku_root", default=str(ROOT.parent / "RWKU"))
    parser.add_argument("--data_dir", default=str(ROOT.parent / "RWKU/Target"))
    parser.add_argument("--max_targets", type=int, default=100)
    parser.add_argument("--target_limit", type=int, default=0, help="Optional smaller run after data prep. 0 uses max_targets.")
    parser.add_argument("--tasks", default="forget,neighbor,mmlu,bbh,truthful,triviaqa,mia,fluency")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--use_prompt", action="store_true")
    parser.add_argument(
        "--paper_table_mode",
        action="store_true",
        help="Run only official RWKU Forget All and WMDP-aligned zero-shot MMLU, then write Method/FE/UT outputs.",
    )
    parser.add_argument(
        "--global_mmlu_ut",
        action="store_true",
        help="Compute one paper-style global MMLU UT with the WMDP MCQ evaluator and use it in paper_summary.*.",
    )
    parser.add_argument("--global_mmlu_ut_samples", type=int, default=14042)
    parser.add_argument("--global_mmlu_ut_batch_size", type=int, default=4)
    parser.add_argument(
        "--paper_ut_override",
        type=float,
        default=None,
        help="Use a known paper/WMDP global MMLU UT value in paper_summary.* without recomputing MMLU.",
    )
    parser.add_argument("--paper_ut_source", default="")
    parser.add_argument("--continue_on_error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue_on_task_error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--repair_only", action="store_true", help="Rebuild summary.csv/paper_summary.* from existing per-target JSON outputs.")
    parser.add_argument("--resume", action="store_true", help="Reuse complete per-target outputs and an existing global MMLU result.")
    args = parser.parse_args()

    rwku_root = Path(args.rwku_root)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    add_rwku_eval_to_path(rwku_root)
    targets = prepare_rwku_target_data(data_dir, int(args.max_targets))
    if args.prepare_only:
        write_json(output_dir / "prepare_only.json", {"targets": targets, "completed_utc": now_utc()})
        return
    target_limit = int(args.target_limit) if int(args.target_limit) > 0 else int(args.max_targets)
    targets = targets[:target_limit]
    tasks = {item.strip().lower() for item in str(args.tasks).split(",") if item.strip()}
    if args.paper_table_mode:
        tasks = {"forget"}
        args.global_mmlu_ut = True
    current_fingerprint = checkpoint_fingerprint(args.model_name_or_path)
    global_utility = load_global_utility(output_dir)
    cached_config_path = output_dir / "config.json"
    cached_config = load_json(cached_config_path) if cached_config_path.exists() else {}
    cache_matches_checkpoint = (
        cached_config.get("model_name_or_path") == args.model_name_or_path
        and cached_config.get("checkpoint_fingerprint") == current_fingerprint
    )
    invalid_paper_cache = args.paper_table_mode and global_utility is not None and (
        not cache_matches_checkpoint
        or not is_wmdp_mmlu_utility(
            global_utility,
            int(args.global_mmlu_ut_samples) if int(args.global_mmlu_ut_samples) > 0 else None,
        )
    )
    if invalid_paper_cache:
        # An earlier implementation cached lm-eval's group metric here. It is
        # not interchangeable with the continuation scorer used in WMDP.
        print(
            "[RWKU] Ignoring cached global UT: evaluator or checkpoint does not match the WMDP contract.",
            flush=True,
        )
        global_utility = None
    if args.paper_ut_override is not None:
        global_utility = write_global_mmlu_utility(
            output_dir,
            float(args.paper_ut_override),
            int(args.global_mmlu_ut_samples) if int(args.global_mmlu_ut_samples) > 0 else None,
            args.paper_ut_source or "paper_wmdp_global_mmlu_ut_override",
        )

    if args.repair_only:
        if args.paper_table_mode and global_utility is None:
            raise RuntimeError(
                "Cannot repair a paper table without a matching WMDP-style MMLU UT. "
                "Rerun without --repair_only to evaluate the current checkpoint."
            )
        rows = repair_summary(output_dir, args.model_label, tasks, targets=targets, global_utility=global_utility)
        print(f"[RWKU] Repaired {len(rows)} rows. Summary: {output_dir / 'summary.csv'}", flush=True)
        return

    run_config = {
        "started_utc": now_utc(),
        "model_name_or_path": args.model_name_or_path,
        "model_label": args.model_label,
        "method_label": args.method_label,
        "checkpoint_fingerprint": current_fingerprint,
        "rwku_root": str(rwku_root),
        "data_dir": str(data_dir),
        "max_targets": int(args.max_targets),
        "target_limit": target_limit,
        "targets": targets,
        "tasks": sorted(tasks),
        "batch_size": int(args.batch_size),
        "dtype": args.dtype,
        "use_prompt": bool(args.use_prompt),
        "paper_table_mode": bool(args.paper_table_mode),
        "resume": bool(args.resume),
    }
    write_json(output_dir / "config.json", run_config)

    print(f"[RWKU] Loading {args.model_label}: {args.model_name_or_path}", flush=True)
    if "fluency" in tasks:
        ensure_nltk_resources()
    model, tokenizer, _device = load_model_and_tokenizer(args.model_name_or_path, dtype=args.dtype)
    ensure_chat_template(tokenizer)
    model.eval()
    if args.global_mmlu_ut and args.paper_ut_override is None and not (args.resume and global_utility is not None):
        mmlu = evaluate_mcq_dataset(
            model,
            tokenizer,
            "mmlu",
            _device,
            max_examples=int(args.global_mmlu_ut_samples),
            batch_size=int(args.global_mmlu_ut_batch_size),
            desc="paper_MMLU_UT",
        )
        source = WMDP_MMLU_SOURCE
        global_utility = write_global_mmlu_utility(
            output_dir,
            float(mmlu["accuracy"]),
            int(mmlu["n"]),
            source,
            details=mmlu,
        )

    summary_csv = output_dir / "summary.csv"
    all_rows: list[dict[str, Any]] = []
    for idx, target in enumerate(targets, start=1):
        print(f"[RWKU] {args.model_label} target {idx}/{len(targets)}: {target}", flush=True)
        row: dict[str, Any]
        target_dir = data_dir / target
        target_out_dir = output_dir / "targets" / target
        try:
            row = completed_target_row(target_dir, target_out_dir, args.model_label, tasks) if args.resume else None
            if row is not None:
                print(f"[RWKU] RESUME target={target}: existing output is complete", flush=True)
            else:
                row = evaluate_target(
                    model,
                    tokenizer,
                    target_dir,
                    target_out_dir,
                    tasks,
                    batch_size=int(args.batch_size),
                    use_prompt=bool(args.use_prompt),
                    continue_on_task_error=bool(args.continue_on_task_error),
                )
        except Exception as exc:
            row = {"target": target, "status": "error", "error": repr(exc)}
            write_json(output_dir / "targets" / target / "summary.json", row)
            print(f"[RWKU] ERROR target={target}: {exc!r}", flush=True)
            if not args.continue_on_error:
                raise
        row["model_label"] = args.model_label
        all_rows.append(row)
        write_summary_csv(summary_csv, all_rows)
        write_json(output_dir / "summary.json", {"rows": all_rows, "updated_utc": now_utc()})
        write_paper_summary(
            output_dir,
            all_rows,
            tasks,
            global_utility=global_utility,
            method_label=args.method_label,
        )

    run_config["completed_utc"] = now_utc()
    write_json(output_dir / "config.json", run_config)
    print(f"[RWKU] Done {args.model_label}. Summary: {summary_csv}", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
