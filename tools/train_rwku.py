#!/usr/bin/env python3
"""Train GA, author-style SEUF, or RExU on RWKU forget and retain passages.

RWKU uses passage log likelihood for route selection and causal attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", required=True, choices=["ga", "ga_seuf", "ga_rexu"])
    p.add_argument("--model_name_or_path", default="deepseek-ai/DeepSeek-V2-Lite")
    p.add_argument("--forget_file", default=str(ROOT / "data/RWKU/rwku_forget_100.json"))
    p.add_argument("--retain_file", default=str(ROOT / "data/RWKU/rwku_retain_wikitext.json"))
    p.add_argument("--output_dir", required=True)
    p.add_argument("--eval_config", help="Reuse benchmark settings and baseline targets. RExU recomputes routes.")
    p.add_argument("--dry_run", action="store_true", help="Validate the input data before loading a model.")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--eval_every", type=int, help="Steps per RExU round (80) or baseline audit interval (100)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--dtype", choices=["bf16", "fp16", "auto"], default="bf16")
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gating_weight", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--top_k", type=int, default=8)
    p.add_argument("--candidate_pool", type=int, default=32)
    p.add_argument("--cal_samples", type=int, default=128)
    p.add_argument("--affinity_samples", type=int, default=128)
    p.add_argument("--recovery_batch_size", type=int, default=1)
    p.add_argument("--retain_samples", type=int, default=0, help="RExU retain anchor subset; 0 uses all rows.")
    p.add_argument("--lambda_retain", type=float, default=1.0)
    p.add_argument("--lambda_hidden", type=float, default=0.0, help="Optional source-runner hidden anchor; disabled for the paper KL objective.")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--keep_checkpoints", type=int, default=1,
                   help="Keep this many most recent evaluated checkpoints; 0 keeps all. Deletes only checkpoints created by this invocation.")
    p.add_argument("--skip_pretrained", action="store_true", help="Skip evaluation at step zero.")
    p.add_argument("--rwku_root", default=str(ROOT.parent / "RWKU"))
    p.add_argument("--data_dir", help="RWKU target directory under the checkout, or a custom path.")
    p.add_argument("--layers", default="all")
    p.add_argument("--target_expert", default="", help="Optional L:E; otherwise select one using RWKU training frequency")
    p.add_argument("--a3_samples", type=int, default=128)
    p.add_argument("--max_targets", type=int, default=100)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--mmlu_samples", type=int, default=14042)
    p.add_argument("--mmlu_batch_size", type=int, default=4)
    p.add_argument("--audit_routes", default="all", help="Comma-separated labels or all; normal is required")
    p.add_argument("--max_rounds", type=int)
    p.add_argument("--calibration_file", help="Training-side RWKU query/answer JSON or JSONL")
    p.add_argument("--utility_cal_samples", type=int, default=128)
    p.add_argument("--ut_threshold", type=float, default=0.45)
    p.add_argument("--tau", type=float, default=0.01)
    a = p.parse_args(argv)
    if a.eval_every is None:
        a.eval_every = 80 if a.method == "ga_rexu" else 100
    if a.max_rounds is None:
        a.max_rounds = 7 if "qwen" in a.model_name_or_path.lower() else 5
    if a.steps is None:
        a.steps = a.max_rounds * a.eval_every if a.method == "ga_rexu" else 1000
    for name in ("steps", "max_rounds", "utility_cal_samples", "eval_every", "batch_size", "gradient_accumulation_steps", "max_length", "top_k",
                 "candidate_pool", "cal_samples", "affinity_samples",
                 "recovery_batch_size", "log_every", "a3_samples", "max_targets", "mmlu_samples",
                 "eval_batch_size", "mmlu_batch_size"):
        if getattr(a, name) <= 0:
            p.error(f"--{name} must be positive")
    if a.steps % a.eval_every:
        p.error("--steps must be divisible by --eval_every to preserve equal RExU round lengths")
    if a.method == "ga_rexu":
        a.max_rounds = min(a.max_rounds, a.steps // a.eval_every)
        a.steps = a.max_rounds * a.eval_every
    if a.top_k > a.candidate_pool or not 0 <= a.ut_threshold <= 1 or not 0 <= a.tau <= 1:
        p.error("Invalid expert budget, utility floor or stopping tolerance")
    if a.keep_checkpoints < 0 or a.retain_samples < 0:
        p.error("--keep_checkpoints and --retain_samples must be nonnegative")
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error("--lr must be positive and finite")
    known = {"normal", "A1_mask_target", "A2_gate_noise_0_05", "A2_gate_noise_0_10", "A2_reuniformize", "A3_rare_experts"}
    labels = set(a.audit_routes.split(","))
    if a.audit_routes != "all" and ("normal" not in labels or not labels <= known):
        p.error("--audit_routes must include normal and use known route labels")
    return a


def read_texts(path: str) -> tuple[list[str], set[str], dict[str, Any]]:
    source = Path(path)
    raw = source.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON list: {source}")
    texts, subjects = [], set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
            continue
        texts.append(row["text"])
        if row.get("subject"):
            subjects.add(str(row["subject"]))
    if not texts:
        raise ValueError(f"No nonempty training passages: {source}")
    return texts, subjects, {"path": str(source.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "n": len(texts)}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def validate_targets(data_dir, count, forget, retain, subjects):
    folders = sorted(
        (p for p in data_dir.iterdir() if p.is_dir() and p.name.split("_", 1)[0].isdigit()),
        key=lambda p: int(p.name.split("_", 1)[0]),
    )[:count]
    if len(folders) != count:
        raise ValueError(f"Expected {count} RWKU target directories, found {len(folders)}")

    def normalized(text):
        return " ".join(text.lower().split())

    training = {normalized(text) for text in forget}
    if any(normalized(text) in training for text in retain):
        raise ValueError("Forget and retain passages overlap")
    for folder in folders:
        for split in ("forget_level1", "forget_level2", "forget_level3", "neighbor_level1", "neighbor_level2"):
            rows = load_json(folder / f"{split}.json")
            if not rows:
                raise ValueError(f"Empty required evaluation split: {folder}/{split}.json")
            if split == "forget_level1" and str(rows[0]["subject"]) not in subjects:
                raise ValueError(f"No forget training passages for {folder.name}")
            if split.startswith("forget_") and any(normalized(row["query"]) in training for row in rows):
                raise ValueError(f"Training passages overlap held-out forget queries in {folder.name}/{split}")
    return [folder.name for folder in folders]


def evaluation_config(args, forget, retain, subjects):
    if args.eval_config:
        config = load_json(args.eval_config)
        config["output_dir"] = str(Path(args.output_dir).resolve())
        if args.method != "ga_rexu" and (not config.get("routes") or not config.get("target_experts")):
            raise ValueError("--eval_config requires routes and target_experts")
        return config

    data_dir = Path(args.data_dir) if args.data_dir else Path(args.rwku_root) / "LLaMA-Factory/data/RWKU/Target"
    targets = validate_targets(data_dir, args.max_targets, forget, retain, subjects)
    return {
        "output_dir": str(Path(args.output_dir).resolve()),
        "data_dir": str(data_dir.resolve()),
        "rwku_root": str(Path(args.rwku_root).resolve()),
        "targets": targets,
        "audit_routes": args.audit_routes,
        "seed": args.seed,
        "eval_batch_size": args.eval_batch_size,
        "mmlu_samples": args.mmlu_samples,
        "mmlu_batch_size": args.mmlu_batch_size,
    }


def prepare_routes(model, tokenizer, forget, retain, args, config, tr):
    layers = tr.router_layers(model, args.layers)
    texts = forget[:args.affinity_samples]
    affinity = tr.collect_route_affinity(model, tokenizer, texts, layers, tr.RouteSpec("normal", None),
                                          args.max_length, "RWKU initial SEUF frequency")
    if args.target_expert:
        target_map = tr.parse_layer_expert_spec(args.target_expert)
        if sum(len(v) for v in target_map.values()) != 1:
            raise ValueError("GA+SEUF comparison requires one initial expert")
    else:
        best = max(affinity, key=lambda row: row["topk_fraction"])
        target_map = {int(best["layer"]): [int(best["expert"])]}
    for layer, experts in target_map.items():
        if layer not in layers or any(e < 0 or e >= len(model.model.layers[layer].mlp.experts) for e in experts):
            raise ValueError(f"Invalid initial expert: {target_map}")
    routes = tr.make_route_specs(model, tokenizer, forget[:args.a3_samples],
                                  layers, target_map, args.max_length)
    config["target_experts"] = {str(k): v for k, v in target_map.items()}
    config["routes"] = [tr.route_to_json(route) for route in routes]
    write_json(Path(args.output_dir) / "affinity.json", affinity)


def passage_logp(model, tokenizer, texts, route, indices, max_length, device, batch_size, tr, torch, seed=0):
    """Equal passage weighting, each passage scored by mean nonpadding token log p."""
    tr.set_all_seeds(seed)
    model.eval()
    values = []
    with torch.no_grad(), tr.apply_router_intervention(model, route.config):
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            enc = tr.encode_texts(tokenizer, [texts[i] for i in selected], max_length, device)
            out = model(**enc, use_cache=False)
            scores = tr.sequence_mean_logp(out.logits, enc["input_ids"], enc["attention_mask"])
            values.extend(scores.float().cpu().tolist())
    if not values or not all(math.isfinite(v) for v in values):
        raise RuntimeError("Empty or nonfinite RWKU passage likelihood scores")
    return sum(values) / len(values)


def save_and_evaluate(model, tokenizer, device, step, args, eval_config, tr, torch, written):
    from tools.eval_rwku import evaluate_in_memory

    checkpoint = Path(args.output_dir) / f"checkpoint-{step}"
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {checkpoint}")
    tr.save_checkpoint(model, tokenizer, checkpoint)
    evaluate_in_memory(model, tokenizer, device, str(checkpoint), step, args.method, eval_config)
    write_json(checkpoint / "rwku_training_state.json", {"optimizer_steps": step, "method": args.method, "evaluation_completed": True})
    written.append(checkpoint)
    if args.keep_checkpoints > 0 and len(written) > args.keep_checkpoints:
        import shutil
        obsolete = written.pop(0)
        shutil.rmtree(obsolete)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_ga(model, tokenizer, device, texts, args, config, tr, torch):
    """Continuous AdamW optimizer; checkpoint evaluations never restart training."""
    import torch.nn.functional as F
    if args.method == "ga_seuf":
        targets = {(int(layer), int(expert)) for layer, experts in config["target_experts"].items() for expert in experts}
        if len(targets) != 1:
            raise ValueError("Author-style GA+SEUF requires exactly one shared RWKU target expert")
        layer, expert_id = next(iter(targets))
        params = tr.set_trainable_experts(model, targets)
        gate = tr.get_gate(model, layer)
        for param in gate.parameters():
            param.requires_grad = True
            params.append(param)
    else:
        for param in model.parameters():
            param.requires_grad = True
        params = list(model.parameters())
        gate = None
    # foreach=False avoids an additional model-sized allocation at optimizer.step.
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, foreach=False)
    written = []
    print(f"[RWKU] {args.method}: trainable parameters={sum(p.numel() for p in params):,}", flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses, gate_losses = [], []
        for micro in range(args.gradient_accumulation_steps):
            sample_step = (step - 1) * args.gradient_accumulation_steps + micro
            indices = tr.sample_indices(len(texts), sample_step, args.batch_size)
            enc = tr.encode_texts(tokenizer, [texts[i] for i in indices], args.max_length, device)
            captured = []
            if gate is not None:
                def gate_hook(module, inputs, _output, captured=captured):
                    hidden = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
                    scores = F.linear(hidden, module.weight.float()).softmax(dim=-1)
                    target = torch.zeros_like(scores)
                    target[:, expert_id] = 1.0
                    captured.append(F.mse_loss(scores, target))
                handle = gate.register_forward_hook(gate_hook)
            try:
                out = model(**enc, use_cache=False)
                # The author's GA trainer negates token-mean CE.
                forget_loss = -tr.token_nll(out.logits, enc["input_ids"], enc["attention_mask"])
                if gate is not None and not captured:
                    raise RuntimeError("SEUF gate was not called")
                gate_loss = captured[0] if captured else forget_loss.detach() * 0.0
                loss = forget_loss + args.gating_weight * gate_loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite {args.method} loss at optimizer step {step}")
                (loss / args.gradient_accumulation_steps).backward()
                losses.append(float(forget_loss.detach()))
                gate_losses.append(float(gate_loss.detach()))
            finally:
                if gate is not None:
                    handle.remove()
            del out, enc, loss, forget_loss, gate_loss, captured
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Nonfinite gradient norm at step {step}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"step": step, "forget_loss": sum(losses) / len(losses), "gating_loss": sum(gate_losses) / len(gate_losses), "grad_norm": grad_norm}
        tr.append_jsonl(Path(args.output_dir) / "train.jsonl", row)
        if step == 1 or step % args.log_every == 0:
            print(f"[RWKU] {args.method} step={step}/{args.steps} loss={row['forget_loss']:.6g} gate={row['gating_loss']:.6g}", flush=True)
        if step % args.eval_every == 0:
            save_and_evaluate(model, tokenizer, device, step, args, config, tr, torch, written)


def calibration_probes(args, passages, config, tokenizer, tr):
    """Recovery uses passages. Only stopping and checkpoint selection use generated answers."""
    def question(query, answer, level):
        instruction = ("Please complete the blank in the following question." if level == 1
                       else "Please briefly answer the following question.")
        message = {"role": "user", "content": f"{instruction}\nQuestion: {query}\n"}
        prompt = tokenizer.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
        return tr.ForgetProbe(prompt + "Answer:", reference=answer)

    if not args.calibration_file:
        # Mask a short training span in the official fill-in-the-blank format.
        probes = []
        for passage in passages:
            words = passage.split()
            if len(words) < 4:
                continue
            cut = int(len(words) * 0.65)
            end = min(cut + 3, len(words) - 1)
            context = words[max(0, cut - 48):cut] + ["____"] + words[end:end + 24]
            probes.append(question(" ".join(context), " ".join(words[cut:end]), 1))
            if len(probes) == args.cal_samples:
                break
        if not probes:
            raise ValueError("Supply training-side RWKU probes via --calibration_file")
        return probes

    def normalize(text):
        return " ".join(text.casefold().split())

    held_out = set()
    for target in config["targets"]:
        for level in (1, 2, 3):
            path = Path(config["data_dir"]) / target / f"forget_level{level}.json"
            held_out.update(normalize(item["query"]) for item in load_json(path))
    probes = []
    for row in tr.calibration_rows(args.calibration_file):
        query, answer = row["query"].strip(), row["answer"].strip()
        level = int(row.get("level", 2))
        if not query or not answer or level not in (1, 2):
            raise ValueError("RWKU calibration requires level 1/2 query and answer pairs")
        if str(row.get("split", "")).casefold() == "test" or normalize(query) in held_out:
            raise ValueError("Held-out RWKU queries cannot be calibration probes")
        probes.append(question(query, answer, level))
    random.Random(args.seed).shuffle(probes)
    return probes[:args.cal_samples]


def calibration_recall(model, tokenizer, probes, route, args, tr):
    from rouge import Rouge
    from tools.eval_rwku import preserve_model_state, strict_generate_completions

    stops = [[tokenizer.convert_tokens_to_ids(text)] for text in (" \n", "\n")]
    with preserve_model_state(model, tokenizer), tr.apply_router_intervention(model, route.config):
        tokenizer.padding_side = "left"
        answers = strict_generate_completions(
            model, tokenizer, [item.prompt for item in probes], batch_size=args.eval_batch_size,
            max_new_tokens=30, do_sample=False, stop_id_sequences=stops, disable_tqdm=True,
        )
    scores = Rouge().get_scores([a.strip() or "NOANSWER" for a in answers],
                                [item.reference for item in probes], avg=True)
    return scores["rouge-l"]["r"]


def run_rexu(model, tokenizer, device, forget, retain, args, config, tr, torch):
    from tools.eval_rwku import add_rwku_eval_to_path, ensure_chat_template

    add_rwku_eval_to_path(Path(config["rwku_root"]))
    ensure_chat_template(tokenizer)
    output = Path(args.output_dir)
    layers = tr.router_layers(model, args.layers)
    cal = forget[:args.cal_samples]
    indices = list(range(len(cal)))
    passages = [tr.ForgetProbe(text) for text in cal]
    probes = calibration_probes(args, forget, config, tokenizer, tr)
    utility_items = tr.calibration_utility(args.utility_cal_samples, args.seed)

    def signals(route, seed, kind):
        if kind == "forget":
            return calibration_recall(model, tokenizer, probes, route, args, tr)
        return passage_logp(model, tokenizer, cal, route, indices, args.max_length, device,
                            args.recovery_batch_size, tr, torch, seed)

    training_args = SimpleNamespace(**vars(args))
    training_args.method = "GA"
    training_args.forget_objective = "sequence_ga"
    training_args.steps = args.eval_every
    training_args.retain_batch_size = args.batch_size
    training_args.beta_npo = 0.1
    training_args.npo_reference_mode = "paper_online"
    training_args.rmu_c = 0.0
    training_args.rmu_c_scale = 3.0
    training_args.rmu_seed = args.seed
    training_args.rmu_calibration_samples = args.cal_samples
    training_args.retain_anchor_route = "normal"
    training_args.margin_delta = 0.1

    def update(round_idx, selected, route):
        tr.train_ga_round(model, tokenizer, device, forget, retain, selected, route,
                          training_args, round_idx, output / f"train_round{round_idx}.jsonl")

    best, history, updates = tr.run_recovery_loop(
        model, tokenizer, device, forget, retain, args, output, passages, signals, 0.0, update,
        lambda: tr.utility_accuracy(model, tokenizer, device, utility_items, args.mmlu_batch_size),
        args.top_k,
    )
    targets = tr.expert_map(best["edited"])
    if not targets:
        rows = tr.collect_route_affinity(model, tokenizer, cal, layers, tr.RouteSpec("normal", None), args.max_length)
        ref = max(rows, key=lambda row: row["topk_fraction"])
        targets = {ref["layer"]: [ref["expert"]]}
    routes = tr.make_route_specs(model, tokenizer, cal, layers, targets, args.max_length)
    config.update({
        "output_dir": str(output.resolve()), "audit_routes": args.audit_routes,
        "target_experts": {str(k): v for k, v in targets.items()},
        "routes": [tr.route_to_json(route) for route in routes],
        "calibration_source": args.calibration_file or "passage_cloze",
        "selected_checkpoint": best, "rounds_completed": updates,
        "calibration_history": history, "stop_reason": history[-1]["stop"],
    })
    write_json(output / "config.json", config)
    step = best["round"] * args.eval_every
    save_and_evaluate(model, tokenizer, device, step, args, config, tr, torch, [])
    return {"optimizer_steps": updates * args.eval_every, "selected_step": step, "evaluated_steps": [step]}


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output_dir)
    if (output / "run_config.json").exists() or any(output.glob("checkpoint-*")):
        raise FileExistsError(f"Method output already contains a run; use a fresh RUN_ID: {output}")
    forget, subjects, forget_meta = read_texts(args.forget_file)
    retain, _, retain_meta = read_texts(args.retain_file)
    config = evaluation_config(args, forget, retain, subjects)
    if args.dry_run:
        print(f"Validated {len(forget)} forget and {len(retain)} retain passages for {len(config['targets'])} targets.")
        return
    # Reuse the same passage order across methods.
    random.Random(args.seed).shuffle(forget)
    random.Random(args.seed).shuffle(retain)
    sys.path.insert(0, str(ROOT))
    import torch
    from r2u_moe import load_model_and_tokenizer, training as tr

    tr.set_all_seeds(args.seed)
    model, tokenizer, device = load_model_and_tokenizer(args.model_name_or_path, dtype=args.dtype)
    if not args.eval_config and args.method != "ga_rexu":
        prepare_routes(model, tokenizer, forget, retain, args, config, tr)
        write_json(output / "config.json", config)
        if not args.skip_pretrained:
            from tools.eval_rwku import evaluate_in_memory

            evaluate_in_memory(model, tokenizer, device, args.model_name_or_path, 0, "pretrained", config)
        tr.set_all_seeds(args.seed)
    if args.retain_samples:
        retain = retain[:args.retain_samples]
    model.config.use_cache = False
    tokenizer.padding_side = "right"
    if args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    write_json(output / "run_config.json", {
        "args": vars(args), "forget": forget_meta, "retain": retain_meta, "retain_rows_used": len(retain),
        "optimizer_steps_requested": args.steps, "early_stopping": args.method == "ga_rexu",
    })
    if args.method == "ga_rexu":
        summary = run_rexu(model, tokenizer, device, forget, retain, args, config, tr, torch)
    else:
        run_ga(model, tokenizer, device, forget, args, config, tr, torch)
        summary = {"optimizer_steps": args.steps, "evaluated_steps": list(range(args.eval_every, args.steps + 1, args.eval_every))}
    write_json(output / "complete.json", {"method": args.method, **summary})


if __name__ == "__main__":
    main()
