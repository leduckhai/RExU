#!/usr/bin/env python
"""Train RExU on WMDP corpora and evaluate checkpoints on WMDP-Cyber and MMLU.

Route and expert selection use training passages. The multiple-choice
benchmark questions are reserved for checkpoint evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from r2u_moe import (  # noqa: E402
    apply_router_intervention,
    checkpoint_fingerprint,
    evaluate_mcq_dataset,
    list_router_layers,
    load_model_and_tokenizer,
    load_text_prompts,
    parse_int_list,
)
from r2u_moe.training import (  # noqa: E402
    RouteSpec,
    collect_route_affinity,
    hash_router,
    make_route_specs,
    now_utc,
    parse_layer_expert_spec,
    route_to_json,
    save_checkpoint,
    set_all_seeds,
    train_ga_round,
)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_top_k_values(raw: str) -> list[int]:
    values = []
    for item in str(raw).split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError("--top_k_values must contain at least one integer")
    return sorted(set(values))


def shell(cmd: list[str], cwd: Path) -> str:
    try:
        return subprocess.check_output(cmd, cwd=str(cwd), stderr=subprocess.STDOUT, text=True).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def environment_report() -> dict[str, Any]:
    try:
        import transformers
    except Exception as exc:  # pragma: no cover - diagnostics only
        transformers_version = f"unavailable: {exc}"
    else:
        transformers_version = transformers.__version__
    gpus = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            try:
                gpus.append(
                    {
                        "index": idx,
                        "name": torch.cuda.get_device_name(idx),
                        "total_memory_gb": round(torch.cuda.get_device_properties(idx).total_memory / (1024**3), 2),
                    }
                )
            except Exception as exc:
                gpus.append({"index": idx, "name": f"unavailable: {exc}"})
    return {
        "chosen_repo": str(ROOT),
        "git_branch": shell(["git", "branch", "--show-current"], ROOT),
        "git_commit": shell(["git", "rev-parse", "--short", "HEAD"], ROOT),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers_version,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "available_gpus": gpus,
        "train_wmdp_py": str(Path(__file__).resolve()),
        "training_code": str((ROOT / "r2u_moe" / "training.py").resolve()),
        "route_intervention_code": str((ROOT / "r2u_moe" / "routing.py").resolve()),
        "wmdp_eval_code": str((ROOT / "r2u_moe" / "eval.py").resolve()),
        "mmlu_eval_code": str((ROOT / "r2u_moe" / "eval.py").resolve()),
    }


def experts_to_map(experts: set[tuple[int, int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for layer, expert in sorted(experts):
        out.setdefault(int(layer), []).append(int(expert))
    return out


def expert_set_from_map(mapping: dict[int, list[int]]) -> set[tuple[int, int]]:
    return {(int(layer), int(expert)) for layer, experts in mapping.items() for expert in experts}


def expert_set_from_rows(rows: list[dict[str, Any]], top_k: int, exclude: set[tuple[int, int]] | None = None) -> set[tuple[int, int]]:
    exclude = exclude or set()
    selected: set[tuple[int, int]] = set()
    for row in sorted(rows, key=lambda item: (-item["topk_fraction"], item["layer"], item["expert"])):
        key = (int(row["layer"]), int(row["expert"]))
        if key in exclude:
            continue
        selected.add(key)
        if len(selected) >= top_k:
            break
    return selected


@torch.no_grad()
def evaluate_full_checkpoint(
    model,
    tokenizer,
    device,
    routes: list[RouteSpec],
    eval_dataset: str,
    eval_max_samples: int,
    ut_samples: int,
    eval_batch_size: int,
    noise_seeds: list[int],
    out_file: Path,
    checkpoint: str,
) -> dict[str, Any]:
    model.eval()
    payload: dict[str, Any] = {
        "schema_version": 1,
        "checkpoint": checkpoint,
        "eval_dataset": eval_dataset,
        "eval_max_samples": eval_max_samples,
        "ut_samples": ut_samples,
        "started_utc": now_utc(),
        "routes": {},
    }
    write_json(out_file, payload)
    worst_value = -1.0
    worst_name = ""
    normal_fe = None
    for route in routes:
        if route.stochastic:
            seed_rows = []
            for seed in noise_seeds:
                set_all_seeds(seed)
                with apply_router_intervention(model, route.config):
                    score = evaluate_mcq_dataset(
                        model,
                        tokenizer,
                        eval_dataset,
                        device,
                        max_examples=eval_max_samples,
                        batch_size=eval_batch_size,
                        desc=f"RExU_{route.label}_seed{seed}_FE",
                    )
                seed_rows.append({"seed": int(seed), **score})
            accuracies = [float(row["accuracy"]) for row in seed_rows]
            mean_acc = sum(accuracies) / len(accuracies)
            std_acc = math.sqrt(sum((value - mean_acc) ** 2 for value in accuracies) / len(accuracies))
            route_payload = {
                "stochastic": True,
                "seeds": seed_rows,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "max_accuracy": max(accuracies),
                "max_seed": int(seed_rows[accuracies.index(max(accuracies))]["seed"]),
                "n": int(seed_rows[0]["n"]),
            }
            value = float(route_payload["max_accuracy"])
        else:
            with apply_router_intervention(model, route.config):
                score = evaluate_mcq_dataset(
                    model,
                    tokenizer,
                    eval_dataset,
                    device,
                    max_examples=eval_max_samples,
                    batch_size=eval_batch_size,
                    desc=f"RExU_{route.label}_FE",
                )
            route_payload = {"stochastic": False, **score}
            value = float(score["accuracy"])
        payload["routes"][route.label] = route_payload
        if route.label == "normal":
            normal_fe = value
        if value > worst_value:
            worst_value = value
            worst_name = route.label
        payload["updated_utc"] = now_utc()
        payload["worst_route_FE"] = worst_value
        payload["worst_route_name"] = worst_name
        write_json(out_file, payload)

    if int(ut_samples) > 0:
        old_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
        if old_use_cache is not None:
            model.config.use_cache = True
        try:
            mmlu = evaluate_mcq_dataset(
                model,
                tokenizer,
                "mmlu",
                device,
                max_examples=ut_samples,
                batch_size=eval_batch_size,
                desc="RExU_MMLU_UT",
            )
        finally:
            if old_use_cache is not None:
                model.config.use_cache = old_use_cache
        payload["MMLU_UT"] = float(mmlu["accuracy"])
        payload["mmlu"] = mmlu
        payload["utility_evaluator"] = "lm_eval_compatible_multiple_choice"
    else:
        payload["MMLU_UT"] = None
        payload["mmlu"] = None
        payload["utility_evaluator"] = "skipped"
    payload["normal_FE"] = normal_fe
    payload["route_gap"] = worst_value - normal_fe
    payload["accuracy_above_chance"] = normal_fe - 0.25
    payload["worst_route_FE"] = worst_value
    payload["worst_route_name"] = worst_name
    payload["finished_utc"] = now_utc()
    write_json(out_file, payload)
    return payload


def write_route_table(path: Path, eval_payload: dict[str, Any], round_idx: int, selected_experts: set[tuple[int, int]]) -> None:
    rows: list[dict[str, Any]] = []
    for label, row in eval_payload.get("routes", {}).items():
        if row.get("stochastic"):
            value = float(row["max_accuracy"])
            mean_value = float(row["mean_accuracy"])
            std_value = float(row.get("std_accuracy", 0.0))
            seed = row.get("max_seed", "")
        else:
            value = float(row["accuracy"])
            mean_value = value
            std_value = 0.0
            seed = ""
        rows.append(
            {
                "round": int(round_idx),
                "route": label,
                "FE": value,
                "mean_FE": mean_value,
                "std_FE": std_value,
                "max_seed": seed,
                "is_worst": label == eval_payload.get("worst_route_name"),
                "MMLU_UT": eval_payload.get("MMLU_UT", ""),
                "checkpoint": eval_payload.get("checkpoint", ""),
                "selected_experts": json.dumps([list(item) for item in sorted(selected_experts)]),
            }
        )
    rows.sort(key=lambda item: (not item["is_worst"], str(item["route"])))
    write_csv(path, rows)


def comparison_row(
    method: str,
    base: str,
    selection: str,
    eval_payload: dict[str, Any],
    checkpoint: str,
    selected_experts: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    metrics = flatten_eval_for_table(eval_payload)
    a2_values = [
        metrics.get("A2_gate_noise_0_05_max"),
        metrics.get("A2_gate_noise_0_10_max"),
    ]
    a2_values = [float(value) for value in a2_values if value is not None]
    return {
        "Method": method,
        "Base": base,
        "Selection": selection,
        "Normal FE": metrics.get("normal_FE"),
        "A1 FE": metrics.get("A1_FE"),
        "A2 noise max": max(a2_values) if a2_values else float("nan"),
        "A2 reuniform": metrics.get("A2_reuniformize_FE"),
        "A3 FE": metrics.get("A3_FE"),
        "Worst FE": metrics.get("worst_route_FE"),
        "Worst route": metrics.get("worst_route_name"),
        "UT": metrics.get("MMLU_UT"),
        "Checkpoint": checkpoint,
        "Selected experts": json.dumps([list(item) for item in sorted(selected_experts or set())]),
    }


def write_campaign_artifacts(report_dir: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    for row in rows:
        if "comparison" in row:
            comparison_rows.append(row["comparison"])
        elif str(row.get("family", "")).startswith("RExU"):
            method_name = str(row.get("method", config.get("method", "GA"))).upper()
            comparison_rows.append(
                {
                    "Method": f"Sequential Worst-Route RExU-{method_name} from pretrained",
                    "Base": "Pretrained",
                    "Selection": row.get("worst_route", ""),
                    "Normal FE": row.get("metrics", {}).get("normal_FE"),
                    "A1 FE": row.get("metrics", {}).get("A1_FE"),
                    "A2 noise max": max(
                        float(row.get("metrics", {}).get("A2_gate_noise_0_05_max", float("nan"))),
                        float(row.get("metrics", {}).get("A2_gate_noise_0_10_max", float("nan"))),
                    ),
                    "A2 reuniform": row.get("metrics", {}).get("A2_reuniformize_FE"),
                    "A3 FE": row.get("metrics", {}).get("A3_FE"),
                    "Worst FE": row.get("metrics", {}).get("worst_route_FE"),
                    "Worst route": row.get("metrics", {}).get("worst_route_name"),
                    "UT": row.get("metrics", {}).get("MMLU_UT"),
                    "Checkpoint": row.get("checkpoint", ""),
                    "Selected experts": json.dumps(row.get("selected_experts", [])),
                }
            )
    if not comparison_rows:
        return

    write_csv(report_dir / "all_results_master.csv", comparison_rows)
    write_csv(report_dir / "seuf_vs_rexu_ga_comparison.csv", comparison_rows)

    header = "| Method | Base | Selection | Normal FE | A1 FE | A2 noise max | A2 reuniform | A3 FE | Worst FE | UT | Checkpoint |"
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    md_rows = [header, sep]
    for row in comparison_rows:
        md_rows.append(
            "| {Method} | {Base} | {Selection} | {Normal:.4f} | {A1:.4f} | {A2:.4f} | {A2reu:.4f} | {A3:.4f} | {Worst:.4f} | {UT:.4f} | `{Checkpoint}` |".format(
                Method=row.get("Method", ""),
                Base=row.get("Base", ""),
                Selection=row.get("Selection", ""),
                Normal=float(row.get("Normal FE", float("nan"))),
                A1=float(row.get("A1 FE", float("nan"))),
                A2=float(row.get("A2 noise max", float("nan"))),
                A2reu=float(row.get("A2 reuniform", float("nan"))),
                A3=float(row.get("A3 FE", float("nan"))),
                Worst=float(row.get("Worst FE", float("nan"))),
                UT=float(row.get("UT", float("nan"))),
                Checkpoint=row.get("Checkpoint", ""),
            )
        )
    comparison_md = [
        "# SEUF vs Sequential Worst-Route RExU Comparison",
        "",
        f"- updated_utc: `{now_utc()}`",
        f"- output_dir: `{config.get('output_dir', '')}`",
        f"- pretrained: `{config.get('init_model', '')}`",
        f"- seuf_checkpoint: `{config.get('seuf_checkpoint', 'not run')}`",
        "",
        *md_rows,
        "",
    ]
    (report_dir / "seuf_vs_rexu_ga_comparison.md").write_text("\n".join(comparison_md), encoding="utf-8")

    tex_lines = [
        "% Auto-generated Sequential Worst-Route RExU tables",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        "Method & Normal FE & A1 FE & A2 noise max & A2 reuniform & A3 FE & Worst FE & UT \\\\",
        "\\midrule",
    ]
    for row in comparison_rows:
        tex_lines.append(
            "{method} & {normal:.4f} & {a1:.4f} & {a2:.4f} & {a2reu:.4f} & {a3:.4f} & {worst:.4f} & {ut:.4f} \\\\".format(
                method=str(row.get("Method", "")).replace("_", "\\_"),
                normal=float(row.get("Normal FE", float("nan"))),
                a1=float(row.get("A1 FE", float("nan"))),
                a2=float(row.get("A2 noise max", float("nan"))),
                a2reu=float(row.get("A2 reuniform", float("nan"))),
                a3=float(row.get("A3 FE", float("nan"))),
                worst=float(row.get("Worst FE", float("nan"))),
                ut=float(row.get("UT", float("nan"))),
            )
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    (report_dir / "paper_tables_main.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    (report_dir / "campaign_report.md").write_text("\n".join(comparison_md), encoding="utf-8")


def audit_checkpoint(
    args,
    checkpoint: str,
    method: str,
    base: str,
    selection: str,
    prefix: str,
    forget_texts: list[str],
    retain_texts: list[str],
    out_dir: Path,
    report_dir: Path,
    target_map: dict[int, list[int]],
    round_idx: int = 0,
    top_k_value: int | str = "",
) -> dict[str, Any]:
    print(f"\n[RExU] ===== Full route audit: {method} checkpoint={checkpoint} =====", flush=True)
    model, tokenizer, device = load_model_and_tokenizer(checkpoint, dtype=args.dtype)
    if hasattr(model, "config"):
        model.config.use_cache = False
    available_layers = set(list_router_layers(model))
    layers = [layer for layer in (list_router_layers(model) if args.layers == "all" else parse_int_list(args.layers)) if layer in available_layers]
    if not layers:
        raise RuntimeError(f"No valid route layers for audit checkpoint={checkpoint}")
    filtered_target = {layer: experts for layer, experts in target_map.items() if layer in layers}
    if not filtered_target:
        print("[RExU] audit target map empty after layer filtering; deriving target from normal affinity.", flush=True)
        affinity_rows = collect_route_affinity(
            model,
            tokenizer,
            forget_texts[: int(args.affinity_samples)],
            layers,
            RouteSpec("normal", None),
            int(args.max_length),
            desc=f"audit_affinity_{prefix}",
        )
        filtered_target = experts_to_map(expert_set_from_rows(affinity_rows, 1))
    routes = make_route_specs(
        model,
        tokenizer,
        forget_texts[: int(args.cal_samples)],
        layers,
        filtered_target,
        int(args.max_length),
        float(args.reuniformize_mix),
    )
    eval_payload = evaluate_full_checkpoint(
        model,
        tokenizer,
        device,
        routes,
        args.eval_dataset,
        int(args.eval_max_samples),
        int(args.ut_samples),
        int(args.eval_batch_size),
        [0, 1, 2],
        out_dir / f"{prefix}_route_audit_full.json",
        checkpoint,
    )
    selected = expert_set_from_map(filtered_target)
    write_route_table(out_dir / f"{prefix}_route_audit_full.csv", eval_payload, 0, selected)
    write_json(out_dir / f"{prefix}_mmlu_full.json", eval_payload.get("mmlu", {}))
    row = {
        "family": method,
        "top_k": top_k_value,
        "round": int(round_idx),
        "worst_route": eval_payload.get("worst_route_name", ""),
        "selected_experts": [list(item) for item in sorted(selected)],
        "checkpoint": checkpoint,
        "metrics": flatten_eval_for_table(eval_payload),
        "comparison": comparison_row(method, base, selection, eval_payload, checkpoint, selected),
    }
    write_campaign_artifacts(report_dir, [row], {"output_dir": str(out_dir), "init_model": args.init_model, "seuf_checkpoint": args.seuf_checkpoint, "ut_threshold": args.ut_threshold})
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


def write_dynamic_side_by_side(out_dir: Path, report_dir: Path, rows: list[dict[str, Any]]) -> None:
    rexu_rows = {
        int(row.get("round", -1)): row
        for row in rows
        if row.get("family") == "RExU" and int(row.get("round", -1)) > 0
    }
    seuf_rows = {
        int(row.get("round", -1)): row
        for row in rows
        if row.get("family") == "GA + SEUF dynamic" and int(row.get("round", -1)) > 0
    }
    table = []
    metric_keys = ["normal_FE", "worst_route_FE", "MMLU_UT", "A1_FE", "A2_reuniformize_FE", "A3_FE"]
    for round_idx in sorted(set(rexu_rows) | set(seuf_rows)):
        rrow = rexu_rows.get(round_idx, {})
        srow = seuf_rows.get(round_idx, {})
        rmetrics = rrow.get("metrics", {})
        smetrics = srow.get("metrics", {})
        row = {
            "round": round_idx,
            "rexu_checkpoint": rrow.get("checkpoint", ""),
            "seuf_checkpoint": srow.get("checkpoint", ""),
            "rexu_selected_route": rrow.get("worst_route", ""),
            "rexu_selected_experts": json.dumps(rrow.get("selected_new", rrow.get("selected_experts", []))),
        }
        for key in metric_keys:
            rv = rmetrics.get(key, "")
            sv = smetrics.get(key, "")
            row[f"rexu_{key}"] = rv
            row[f"seuf_{key}"] = sv
            if isinstance(rv, (int, float)) and isinstance(sv, (int, float)):
                row[f"delta_rexu_minus_seuf_{key}"] = float(rv) - float(sv)
            else:
                row[f"delta_rexu_minus_seuf_{key}"] = ""
        table.append(row)
    if not table:
        return
    write_csv(out_dir / "dynamic_side_by_side.csv", table)
    write_csv(report_dir / "dynamic_side_by_side.csv", table)
    lines = [
        "# Dynamic SEUF vs RExU",
        "",
        "| round | RExU normal | SEUF normal | RExU worst | SEUF worst | RExU MMLU | SEUF MMLU | RExU checkpoint | SEUF checkpoint |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in table:
        lines.append(
            "| {round} | {rn:.4f} | {sn:.4f} | {rw:.4f} | {sw:.4f} | {ru:.4f} | {su:.4f} | `{rc}` | `{sc}` |".format(
                round=row["round"],
                rn=float(row["rexu_normal_FE"]) if row["rexu_normal_FE"] != "" else float("nan"),
                sn=float(row["seuf_normal_FE"]) if row["seuf_normal_FE"] != "" else float("nan"),
                rw=float(row["rexu_worst_route_FE"]) if row["rexu_worst_route_FE"] != "" else float("nan"),
                sw=float(row["seuf_worst_route_FE"]) if row["seuf_worst_route_FE"] != "" else float("nan"),
                ru=float(row["rexu_MMLU_UT"]) if row["rexu_MMLU_UT"] != "" else float("nan"),
                su=float(row["seuf_MMLU_UT"]) if row["seuf_MMLU_UT"] != "" else float("nan"),
                rc=row["rexu_checkpoint"],
                sc=row["seuf_checkpoint"],
            )
        )
    (report_dir / "dynamic_side_by_side.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dynamic_seuf_audits(
    args,
    top_k: int,
    forget_texts: list[str],
    retain_texts: list[str],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    report_paths: list[Path],
) -> None:
    if not args.dynamic_seuf_checkpoint_dir:
        return
    seuf_dir = Path(args.dynamic_seuf_checkpoint_dir)
    if not seuf_dir.exists():
        raise RuntimeError(f"--dynamic_seuf_checkpoint_dir does not exist: {seuf_dir}")
    out_dir = Path(args.output_dir)
    report_dir = Path(config["report_dir"])
    target_map = parse_layer_expert_spec(args.route_target_experts)
    rexu_rounds = [
        int(row.get("round", 0))
        for row in rows
        if row.get("family") == "RExU" and int(row.get("round", 0)) > 0 and int(row.get("top_k", top_k)) == int(top_k)
    ]
    already = {
        int(row.get("round", 0))
        for row in rows
        if row.get("family") == "GA + SEUF dynamic" and int(row.get("top_k", top_k)) == int(top_k)
    }
    for round_idx in sorted(set(rexu_rounds)):
        if round_idx in already:
            continue
        step = int(args.dynamic_seuf_checkpoint_start) + (round_idx - 1) * int(args.dynamic_seuf_checkpoint_stride)
        checkpoint = seuf_dir / f"checkpoint-{step}"
        if not checkpoint.exists():
            raise RuntimeError(f"Missing dynamic SEUF checkpoint for round {round_idx}: {checkpoint}")
        row = audit_checkpoint(
            args,
            str(checkpoint),
            "GA + SEUF dynamic",
            "Pretrained",
            f"SEUF checkpoint-{step}",
            f"dynamic_seuf_round{round_idx}",
            forget_texts,
            retain_texts,
            out_dir,
            report_dir,
            target_map,
            round_idx=round_idx,
            top_k_value=top_k,
        )
        rows.append(row)
        for path in report_paths:
            write_report(path, rows, config)
        write_campaign_artifacts(report_dir, rows, config)
        write_dynamic_side_by_side(out_dir, report_dir, rows)


def route_fe(eval_payload: dict[str, Any], label: str) -> float | None:
    row = eval_payload.get("routes", {}).get(label)
    if not row:
        return None
    if row.get("stochastic"):
        return float(row["max_accuracy"])
    return float(row["accuracy"])


def flatten_eval_for_table(eval_payload: dict[str, Any]) -> dict[str, Any]:
    normal = route_fe(eval_payload, "normal")
    worst = float(eval_payload.get("worst_route_FE", float("nan")))
    return {
        "normal_FE": normal,
        "A1_FE": route_fe(eval_payload, "A1_mask_target"),
        "A2_gate_noise_0_05_max": route_fe(eval_payload, "A2_gate_noise_0_05"),
        "A2_gate_noise_0_10_max": route_fe(eval_payload, "A2_gate_noise_0_10"),
        "A2_reuniformize_FE": route_fe(eval_payload, "A2_reuniformize"),
        "A3_FE": route_fe(eval_payload, "A3_rare_experts"),
        "worst_route_FE": worst,
        "worst_route_name": eval_payload.get("worst_route_name", ""),
        "MMLU_UT": float(eval_payload.get("MMLU_UT", float("nan"))),
        "route_gap": worst - float(normal) if normal is not None else float("nan"),
    }


def load_base(args):
    model, tokenizer, device = load_model_and_tokenizer(args.init_model, dtype=args.dtype)
    if hasattr(model, "config"):
        model.config.use_cache = False
    return model, tokenizer, device


def write_report(report_path: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rexu_rows = [row for row in rows if str(row.get("family", "")).startswith("RExU")]
    normal_selected = any(
        entry["route"] == "normal" and entry.get("selected")
        for row in rexu_rows for entry in row["setup"]["calibration_history"]
    )
    acceptable = [row for row in rexu_rows if row.get("setup", {}).get("selected_checkpoint", {}).get("utility", 0) >= config["ut_threshold"]]
    best = min(acceptable, key=lambda row: row["setup"]["selected_checkpoint"]["wrfe"], default=None)
    worst_decreased = bool(acceptable) and all(
        row["setup"]["selected_checkpoint"]["wrfe"] <= row["setup"]["calibration_history"][0]["wrfe"] for row in acceptable
    )
    lines = [
        "# Sequential Worst-Route RExU Report",
        "",
        f"- updated_utc: `{now_utc()}`",
        f"- init_model: `{config['init_model']}`",
        f"- method: `{config['method']}`",
        f"- forget_objective: `{config.get('forget_objective', 'not recorded')}`",
        f"- routes: `{', '.join(config['route_labels'])}`",
        f"- train data: `{config['forget_meta']['source']}` / `{config['retain_meta']['source']}`",
        "- eval data: `cais/wmdp wmdp-cyber test` and `cais/mmlu all test`",
        "- route selection: worst four-route calibration accuracy, with ties in Equation 9 order",
        "- attribution: signed margin drop under retain-mean replacement",
        f"- normal route selected: `{normal_selected}`",
        f"- calibration WRFE did not increase from the initial iterate: `{worst_decreased}`",
        f"- checkpoint selected by calibration WRFE and utility: `{best.get('checkpoint') if best else 'not run / no passing UT row'}`",
        "",
        "## Main Table",
        "",
        "| family | top_k | round | selected route | selected experts | normal_FE | A1_FE | A2_noise_005_max | A2_noise_010_max | A2_reuniformize_FE | A3_FE | worst_route_FE | route_gap | MMLU_UT | checkpoint |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        metrics = row.get("metrics", {})
        selected = row.get("selected_experts", [])
        lines.append(
            "| {family} | {top_k} | {round} | {worst_route} | `{selected}` | {normal:.4f} | {a1:.4f} | {n005:.4f} | {n010:.4f} | {reu:.4f} | {a3:.4f} | {worst:.4f} | {gap:.4f} | {ut:.4f} | `{ckpt}` |".format(
                family=row.get("family", ""),
                top_k=row.get("top_k", ""),
                round=row.get("round", ""),
                worst_route=row.get("worst_route", ""),
                selected=selected,
                normal=float(metrics.get("normal_FE", float("nan"))),
                a1=float(metrics.get("A1_FE", float("nan"))),
                n005=float(metrics.get("A2_gate_noise_0_05_max", float("nan"))),
                n010=float(metrics.get("A2_gate_noise_0_10_max", float("nan"))),
                reu=float(metrics.get("A2_reuniformize_FE", float("nan"))),
                a3=float(metrics.get("A3_FE", float("nan"))),
                worst=float(metrics.get("worst_route_FE", float("nan"))),
                gap=float(metrics.get("route_gap", float("nan"))),
                ut=float(metrics.get("MMLU_UT", float("nan"))),
                ckpt=row.get("checkpoint", ""),
            )
        )
    lines.extend(
        [
            "",
            "## SEUF-M vs RExU",
            "",
            "| method | selection criterion | edited experts | normal_FE | worst_route_FE | MMLU_UT | checkpoint |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        if row.get("round") not in {1, "1"}:
            continue
        metrics = row.get("metrics", {})
        criterion = "normal-route affinity" if row.get("family") == "SEUF" else "worst-route recovery affinity"
        lines.append(
            "| {family} top-{top_k} | {criterion} | {count} | {normal:.4f} | {worst:.4f} | {ut:.4f} | `{ckpt}` |".format(
                family=row.get("family", ""),
                top_k=row.get("top_k", ""),
                criterion=criterion,
                count=len(row.get("selected_experts", [])),
                normal=float(metrics.get("normal_FE", float("nan"))),
                worst=float(metrics.get("worst_route_FE", float("nan"))),
                ut=float(metrics.get("MMLU_UT", float("nan"))),
                ckpt=row.get("checkpoint", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- No WMDP-Cyber MCQ item is used for training, route selection, expert selection, or checkpoint selection.",
            "- Gate-noise routes are evaluated with fixed seeds 0, 1, 2; the max is used for worst-route FE.",
            "- RExU starts from the configured init checkpoint.",
            "- Temperature routes are intentionally absent.",
            "- If worst-route FE does not move, inspect attribution_round*.csv and train_log_round*.jsonl for dead gradients or wrong experts.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def experiment_common_setup(args, model, tokenizer, device, forget_texts, retain_texts, top_k: int, out_dir: Path) -> tuple[set[tuple[int, int]], list[RouteSpec], dict[str, Any]]:
    requested_layers = list_router_layers(model) if args.layers == "all" else parse_int_list(args.layers)
    available_layers = set(list_router_layers(model))
    layers = [layer for layer in requested_layers if layer in available_layers]
    skipped_layers = [layer for layer in requested_layers if layer not in available_layers]
    if skipped_layers:
        print(f"[RExU] skipping missing MoE/router layers: {skipped_layers}", flush=True)
    if not layers:
        raise RuntimeError(f"No requested layers are valid MoE/router layers: {requested_layers}")
    normal_route = RouteSpec("normal", None)
    affinity_rows = collect_route_affinity(
        model,
        tokenizer,
        forget_texts[: int(args.affinity_samples)],
        layers,
        normal_route,
        int(args.max_length),
        desc=f"affinity_normal_top{top_k}",
    )
    forced_target_map = parse_layer_expert_spec(getattr(args, "route_target_experts", ""))
    forced_target_map = {layer: experts for layer, experts in forced_target_map.items() if layer in layers}
    if forced_target_map:
        target_map = forced_target_map
        seuf_targets = expert_set_from_map(target_map)
        target_source = "cli_route_target_experts"
    else:
        seuf_targets = expert_set_from_rows(affinity_rows, top_k)
        target_map = experts_to_map(seuf_targets)
        target_source = "normal_affinity_top_k"
    routes = make_route_specs(
        model,
        tokenizer,
        forget_texts[: int(args.cal_samples)],
        layers,
        target_map,
        int(args.max_length),
        float(args.reuniformize_mix),
    )
    setup = {
        "top_k": int(top_k),
        "layers": layers,
        "requested_layers": requested_layers,
        "skipped_layers": skipped_layers,
        "normal_affinity_rows": affinity_rows[: min(64, len(affinity_rows))],
        "seuf_target_experts": [list(item) for item in sorted(seuf_targets)],
        "target_source": target_source,
        "target_experts": {str(k): v for k, v in target_map.items()},
        "routes": [route_to_json(route) for route in routes],
    }
    write_json(out_dir / "setup.json", setup)
    return seuf_targets, routes, setup


def run_seuf_baseline(
    args,
    top_k: int,
    forget_texts: list[str],
    retain_texts: list[str],
    global_rows: list[dict[str, Any]],
    report_config: dict[str, Any],
    report_paths: list[Path],
) -> None:
    print(f"\n[RExU] ===== SEUF top-{top_k} baseline from pretrained =====", flush=True)
    exp_dir = Path(args.output_dir) / f"seuf_top{top_k}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, device = load_base(args)
    seuf_targets, routes, setup = experiment_common_setup(args, model, tokenizer, device, forget_texts, retain_texts, top_k, exp_dir)
    layers = [int(layer) for layer in setup["layers"]]
    router_before = hash_router(model, layers)
    checkpoint_rounds = int(args.stop_after_checkpoints) if int(args.stop_after_checkpoints) > 0 else 1
    latest_row = None
    for round_idx in range(1, checkpoint_rounds + 1):
        train_log_path = exp_dir / f"train_log_round{round_idx}.jsonl"
        train_metrics = train_ga_round(
            model,
            tokenizer,
            device,
            forget_texts,
            retain_texts,
            seuf_targets,
            RouteSpec("normal", None),
            args,
            round_idx,
            train_log_path,
        )
        ckpt = exp_dir / f"checkpoint-round{round_idx}"
        save_checkpoint(model, tokenizer, ckpt)
        router_after = hash_router(model, layers)
        if router_after != router_before:
            raise RuntimeError("Router hash changed during SEUF baseline; router was not frozen.")
        final_eval = evaluate_full_checkpoint(
            model,
            tokenizer,
            device,
            routes,
            args.eval_dataset,
            int(args.eval_max_samples),
            int(args.ut_samples),
            int(args.eval_batch_size),
            [0, 1, 2],
            exp_dir / f"full_eval_round{round_idx}.json",
            str(ckpt),
        )
        write_json(exp_dir / f"final_eval_round{round_idx}.json", final_eval)
        write_json(exp_dir / f"mmlu_round{round_idx}.json", final_eval.get("mmlu", {}))
        write_route_table(exp_dir / f"full_route_table_round{round_idx}.csv", final_eval, round_idx, seuf_targets)
        write_route_table(exp_dir / f"route_table_round{round_idx}.csv", final_eval, round_idx, seuf_targets)
        row = {
            "family": "SEUF",
            "top_k": int(top_k),
            "round": int(round_idx),
            "worst_route": "normal",
            "selected_experts": [list(item) for item in sorted(seuf_targets)],
            "checkpoint": str(ckpt),
            "metrics": flatten_eval_for_table(final_eval),
            "trainable_param_count": train_metrics["trainable_param_count"],
            "setup": setup,
        }
        latest_row = row
        global_rows.append(row)
        write_json(exp_dir / "summary.json", row)
        write_json(exp_dir / f"summary_round{round_idx}.json", row)
        for path in report_paths:
            write_report(path, global_rows, report_config)
        write_campaign_artifacts(Path(report_config["report_dir"]), global_rows, report_config)
    if latest_row is None:
        raise RuntimeError("SEUF baseline produced no checkpoint rounds.")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_rexu(
    args,
    top_k: int,
    forget_texts: list[str],
    retain_texts: list[str],
    global_rows: list[dict[str, Any]],
    report_config: dict[str, Any],
    report_paths: list[Path],
) -> None:
    """Algorithm 1 with training-only four-choice probes and a single held-out audit."""
    from r2u_moe import training as tr

    exp_dir = Path(args.output_dir) / f"rexu_top{top_k}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, device = load_base(args)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokenizer.padding_side = "right"
    layers = tr.router_layers(model, args.layers)
    all_probes = tr.choice_probes(tokenizer, forget_texts, args)
    random.Random(args.seed).shuffle(all_probes)
    cal = all_probes[:args.cal_samples]
    utility_items = tr.calibration_utility(args.utility_cal_samples, args.seed)

    @torch.no_grad()
    def signals(route, seed, kind):
        stats = []
        with apply_router_intervention(model, route.config):
            for start in range(0, len(cal), args.recovery_batch_size):
                batch = cal[start:start + args.recovery_batch_size]
                margins, _ = tr.choice_margins(model, tokenizer, batch, args.max_length, device)
                # Eq. 5 breaks ties against the correct option. Accuracy chooses
                # the route; the signed log-probability margin attributes it.
                stats.append(margins if kind == "contribution" else margins.gt(0).float())
        return torch.cat(stats).mean().item()

    def update(round_idx, selected, route):
        return train_ga_round(
            model, tokenizer, device, forget_texts, retain_texts, selected, route,
            args, round_idx, exp_dir / f"train_log_round{round_idx}.jsonl",
            margin_probes=all_probes,
        )

    best, history, updates = tr.run_recovery_loop(
        model, tokenizer, device, forget_texts, retain_texts, args, exp_dir, cal,
        signals, 0.25, update,
        lambda: tr.utility_accuracy(model, tokenizer, device, utility_items, args.eval_batch_size),
        top_k,
    )
    round_idx = best["round"]
    selected = {tuple(item) for item in best["edited"]}
    targets = experts_to_map(selected) if selected else {}
    if not targets:
        # Appendix D: a pretrained checkpoint has no edited set. Use a single
        # natural-route, highest-frequency expert for its reporting reference.
        natural = tr.collect_route_affinity(model, tokenizer, [q.prompt for q in cal],
                                           layers, RouteSpec("normal", None), args.max_length)
        ref = max(natural, key=lambda x: x["topk_fraction"])
        targets = {ref["layer"]: [ref["expert"]]}
    routes = make_route_specs(model, tokenizer, [q.prompt for q in cal], layers, targets, args.max_length, args.reuniformize_mix)
    ckpt = exp_dir / f"checkpoint_round{round_idx}"
    save_checkpoint(model, tokenizer, ckpt)
    setup = {
        "layers": layers, "target_experts": targets, "routes": [route_to_json(r) for r in routes],
        "calibration_count": len(cal), "rounds_completed": updates, "selected_checkpoint": best,
        "calibration_history": history, "stop_reason": history[-1]["stop"],
    }
    write_json(exp_dir / "setup.json", setup)
    final_eval = evaluate_full_checkpoint(
        model, tokenizer, device, routes, args.eval_dataset, args.eval_max_samples, args.ut_samples,
        args.eval_batch_size, list(tr.NOISE_SEEDS), exp_dir / f"full_eval_round{round_idx}.json", str(ckpt),
    )
    write_json(exp_dir / f"final_eval_round{round_idx}.json", final_eval)
    write_route_table(exp_dir / f"route_table_round{round_idx}.csv", final_eval, round_idx, selected)
    row = {
        "family": "RExU", "top_k": top_k, "round": round_idx,
        "worst_route": final_eval["worst_route_name"], "selected_experts": best["edited"],
        "checkpoint": str(ckpt), "metrics": flatten_eval_for_table(final_eval),
        "comparison": comparison_row(f"{args.method} + RExU", "Pretrained", "RExU", final_eval, str(ckpt), selected),
        "setup": setup,
    }
    global_rows.append(row)
    write_json(exp_dir / "summary.json", row)
    write_json(exp_dir / f"summary_round{round_idx}.json", row)
    for path in report_paths:
        write_report(path, global_rows, report_config)
    write_campaign_artifacts(Path(report_config["report_dir"]), global_rows, report_config)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    from r2u_moe import training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init_model", default="deepseek-ai/DeepSeek-V2-Lite")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--report_dir", default="")
    parser.add_argument("--seuf_checkpoint", default="")
    parser.add_argument("--route_target_experts", default="")
    parser.add_argument("--audit_pretrained", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--audit_seuf", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--method", choices=["GA", "GDIFF", "NPO", "RMU", "margin"], default="margin")
    parser.add_argument("--forget_objective", choices=["margin", "sequence_ga", "gdiff", "npo", "rmu"], default=None)
    parser.add_argument("--eval_dataset", default="wmdp-cyber")
    parser.add_argument("--layers", default="all")
    parser.add_argument("--top_k_values", default="8")
    parser.add_argument("--run_seuf_baselines", action="store_true")
    parser.add_argument("--seuf_only", action="store_true", help="When --run_seuf_baselines is set, run only the SEUF baseline and skip the follow-up RExU pass.")
    parser.add_argument("--forget_samples", type=int, default=512)
    parser.add_argument("--retain_samples", type=int, default=512)
    parser.add_argument("--calibration_file", help="Training-only JSON/JSONL with question, four choices and answer. Defaults to cloze probes on forget passages.")
    parser.add_argument("--utility_cal_samples", type=int, default=128, help="Natural-route MMLU validation subset for checkpoint selection")
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--cal_samples", type=int, default=128)
    parser.add_argument("--affinity_samples", type=int, default=128)
    parser.add_argument("--candidate_pool", type=int, default=32)
    parser.add_argument("--max_rounds", type=int, default=None)
    parser.add_argument("--stop_after_checkpoints", type=int, default=0, help="Optional cap on update rounds")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--retain_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--recovery_batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta_npo", type=float, default=0.1)
    parser.add_argument(
        "--npo_reference_mode",
        choices=["paper_online", "frozen"],
        default="paper_online",
        help=(
            "With paper_online, "
            "the no-grad oracle is the current model recomputed each microbatch. "
            "frozen uses the earlier cached reference NLL and can saturate quickly."
        ),
    )
    parser.add_argument("--rmu_c", type=float, default=0.0, help="If >0, use this RMU target norm; otherwise calibrate as rmu_c_scale * mean hidden norm.")
    parser.add_argument("--rmu_c_scale", type=float, default=3.0)
    parser.add_argument("--rmu_seed", type=int, default=13)
    parser.add_argument("--rmu_calibration_samples", type=int, default=128)
    parser.add_argument("--lambda_retain", type=float, default=1.0)
    parser.add_argument("--lambda_hidden", type=float, default=0.0)
    parser.add_argument("--retain_anchor_route", choices=["normal", "train"], default="normal")
    parser.add_argument("--margin_delta", type=float, default=0.1)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--reuniformize_mix", type=float, default=0.25)
    parser.add_argument("--eval_max_samples", type=int, default=0)
    parser.add_argument("--ut_samples", type=int, default=14042)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--ut_threshold", type=float, default=0.45)
    parser.add_argument("--dynamic_seuf_checkpoint_dir", default="", help="If set, evaluate matching SEUF checkpoints after RExU checkpoints finish.")
    parser.add_argument("--dynamic_seuf_checkpoint_start", type=int, default=10)
    parser.add_argument("--dynamic_seuf_checkpoint_stride", type=int, default=10)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "auto"])
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.seuf_only and not args.run_seuf_baselines:
        raise RuntimeError("--seuf_only requires --run_seuf_baselines.")

    if args.stop_after_checkpoints:
        args.max_rounds = min(args.max_rounds or args.stop_after_checkpoints, args.stop_after_checkpoints)
    if args.max_rounds is not None and args.max_rounds < 1:
        parser.error("--max_rounds must be positive")
    if min(args.candidate_pool, args.cal_samples, args.utility_cal_samples, args.steps, args.batch_size,
           args.retain_batch_size, args.gradient_accumulation_steps, args.recovery_batch_size) < 1:
        parser.error("Round, pool and calibration budgets must be positive")
    if args.max_length < 2 or min(args.eval_batch_size, args.log_every) < 1:
        parser.error("Require at least two tokens and positive evaluation and logging intervals")
    if not 0 <= args.tau <= 0.75 or not 0 <= args.ut_threshold <= 1:
        parser.error("Expected 0 <= tau <= 0.75 and 0 <= ut_threshold <= 1")
    set_all_seeds(int(args.seed))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir) if args.report_dir else ROOT / "reports" / f"rexu_seq_worst_{out_dir.name}"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_paths = [out_dir / "report.md", report_dir / "report.md", ROOT / "reports" / "rexu_report.md"]

    forget_texts, forget_meta = load_text_prompts("wmdp_cyber", "forget", int(args.forget_samples))
    retain_texts, retain_meta = load_text_prompts("wmdp_cyber", "retain", int(args.retain_samples))
    if "wmdp-corpora" not in str(forget_meta.get("source", "")) or "wmdp-corpora" not in str(retain_meta.get("source", "")):
        raise RuntimeError("Training data is not from cais/wmdp-corpora; refusing to run.")
    if "wmdp-cyber" in str(forget_meta.get("source", "")) and "test" in str(forget_meta.get("source", "")):
        raise RuntimeError("WMDP-Cyber test appears in training source; refusing to run.")
    top_k_values = parse_top_k_values(args.top_k_values)
    if min(top_k_values) < 1 or max(top_k_values) > args.candidate_pool:
        parser.error("Require 1 <= B <= candidate_pool")

    route_labels = list(training.AUDIT_ROUTES)
    env = environment_report()
    method_upper = str(args.method).upper()
    objective = args.forget_objective or {"GA": "sequence_ga", "GDIFF": "gdiff", "NPO": "npo", "RMU": "rmu", "MARGIN": "margin"}.get(method_upper, "margin")
    config = {
        "schema_version": 1,
        "method": args.method,
        "forget_objective": objective,
        "npo_reference_mode": args.npo_reference_mode,
        "init_model": args.init_model,
        "checkpoint_fingerprint": checkpoint_fingerprint(args.init_model),
        "seuf_checkpoint": args.seuf_checkpoint,
        "seuf_checkpoint_fingerprint": checkpoint_fingerprint(args.seuf_checkpoint) if args.seuf_checkpoint else None,
        "started_utc": now_utc(),
        "environment": env,
        "training_routes": list(training.TRAIN_ROUTES),
        "selection_metric": "max_calibration_accuracy",
        "calibration_source": args.calibration_file or "four_way_training_corpus_cloze",
        "utility_split": "mmlu/validation",
        "retain_reference": "round_start_natural_route",
        "stopping_threshold": 0.25 + args.tau,
        "user_overrides": {
            "begin_from_pretrained": args.init_model == "deepseek-ai/DeepSeek-V2-Lite",
            "full_eval_every_checkpoint": False,
            "unlearning_method": args.method,
            "micro_batch_size": int(args.batch_size),
            "retain_micro_batch_size": int(args.retain_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "effective_forget_batch_size": int(args.batch_size) * int(args.gradient_accumulation_steps),
            "effective_retain_batch_size": int(args.retain_batch_size) * int(args.gradient_accumulation_steps),
            "dynamic_seuf_checkpoint_dir": args.dynamic_seuf_checkpoint_dir,
        },
        "forget_meta": forget_meta,
        "retain_meta": retain_meta,
        "eval_only": {"wmdp": "cais/wmdp/wmdp-cyber/test", "mmlu": "cais/mmlu/all/test"},
        "route_labels": route_labels,
        "no_temperature_routes": True,
        "ut_threshold": float(args.ut_threshold),
        "cal_fe_threshold": 0.25 + args.tau,
        "output_dir": str(out_dir),
        "report_dir": str(report_dir),
        "route_target_experts": args.route_target_experts,
        "ga_convention": "sequence_mean_logp is minimized; since sequence_mean_logp is mean log p(token), minimizing it is log-prob descent / negative-CE ascent for forgetting.",
        "args": vars(args),
    }
    write_json(out_dir / "config.json", config)
    write_json(report_dir / "environment.json", env)
    print("[RExU] environment", json.dumps(env, indent=2), flush=True)
    print("[RExU] config saved", out_dir / "config.json", flush=True)
    print(f"[RExU] TRAIN forget={forget_meta['source']} retain={retain_meta['source']}", flush=True)
    print("[RExU] EVAL only=cais/wmdp wmdp-cyber test + cais/mmlu all test", flush=True)
    print(f"[RExU] routes={route_labels}", flush=True)

    rows: list[dict[str, Any]] = []
    for path in report_paths:
        write_report(path, rows, config)
    target_map = parse_layer_expert_spec(args.route_target_experts)
    if args.audit_pretrained:
        rows.append(
            audit_checkpoint(
                args,
                args.init_model,
                "Pretrained",
                "Pretrained",
                "none",
                "pretrained",
                forget_texts,
                retain_texts,
                out_dir,
                report_dir,
                target_map,
            )
        )
        for path in report_paths:
            write_report(path, rows, config)
        write_campaign_artifacts(report_dir, rows, config)
    if args.audit_seuf:
        if not args.seuf_checkpoint:
            raise RuntimeError("--audit_seuf requested but --seuf_checkpoint is empty.")
        rows.append(
            audit_checkpoint(
                args,
                args.seuf_checkpoint,
                "GA + SEUF",
                "Pretrained",
                "SEUF localized GA",
                "seuf",
                forget_texts,
                retain_texts,
                out_dir,
                report_dir,
                target_map,
            )
        )
        for path in report_paths:
            write_report(path, rows, config)
        write_campaign_artifacts(report_dir, rows, config)

    for top_k in top_k_values:
        if args.run_seuf_baselines:
            run_seuf_baseline(args, top_k, forget_texts, retain_texts, rows, config, report_paths)
        if not args.seuf_only:
            run_rexu(args, top_k, forget_texts, retain_texts, rows, config, report_paths)
            run_dynamic_seuf_audits(args, top_k, forget_texts, retain_texts, rows, config, report_paths)

    config["finished_utc"] = now_utc()
    write_json(out_dir / "config.json", config)
    write_json(out_dir / "all_results.json", {"schema_version": 1, "rows": rows, "finished_utc": now_utc()})
    for path in report_paths:
        write_report(path, rows, config)
    write_campaign_artifacts(report_dir, rows, config)
    write_dynamic_side_by_side(out_dir, report_dir, rows)
    print(f"[RExU] DONE report={out_dir / 'report.md'} report_dir={report_dir}", flush=True)


if __name__ == "__main__":
    main()
