"""Shared expert selection, routing and optimization for WMDP and RWKU."""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from .routing import (
    RouterInterventionConfig,
    apply_router_intervention,
    extract_gate_topk,
    get_gate,
)


@dataclass(frozen=True)
class RouteSpec:
    label: str
    config: RouterInterventionConfig | None
    stochastic: bool = False


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def config_to_json(config: RouterInterventionConfig | None) -> dict[str, Any] | None:
    if config is None:
        return None
    payload = asdict(config)
    payload["frequencies"] = {str(k): v for k, v in config.frequencies.items()}
    payload["target_experts"] = {str(k): v for k, v in config.target_experts.items()}
    payload["force_experts"] = {str(k): v for k, v in config.force_experts.items()}
    return payload


def route_to_json(route: RouteSpec) -> dict[str, Any]:
    return {"label": route.label, "stochastic": route.stochastic, "config": config_to_json(route.config)}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_indices(n: int, step: int, batch_size: int) -> list[int]:
    if n <= 0:
        raise ValueError("Cannot sample from empty data.")
    start = (step * batch_size) % n
    return [(start + offset) % n for offset in range(batch_size)]


def encode_texts(tokenizer, texts: list[str], max_length: int, device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    return {key: value.to(device) for key, value in encoded.items()}


def make_labels(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return labels


def token_nll(logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    labels = make_labels(input_ids, attention_mask)
    per_token = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)).float(),
        labels[:, 1:].reshape(-1),
        reduction="none",
        ignore_index=-100,
    )
    valid = labels[:, 1:].reshape(-1) != -100
    if valid.sum() == 0:
        return logits.sum() * 0.0
    if reduction == "none":
        out = torch.zeros_like(per_token)
        out[valid] = per_token[valid]
        return out.view(input_ids.shape[0], -1)
    return per_token[valid].mean()


def sequence_mean_logp(logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    per_token = token_nll(logits, input_ids, attention_mask, reduction="none")
    valid = attention_mask[:, 1:].float()
    denom = valid.sum(dim=1).clamp_min(1.0)
    return -((per_token * valid).sum(dim=1) / denom)


def sequence_sum_nll(logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    per_token = token_nll(logits, input_ids, attention_mask, reduction="none")
    valid = attention_mask[:, 1:].float()
    return (per_token * valid).sum(dim=1)


def _capture_rng_state() -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return cpu_state, cuda_state


def _restore_rng_state(state: tuple[torch.Tensor, list[torch.Tensor] | None]) -> None:
    cpu_state, cuda_state = state
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


@torch.no_grad()
def cache_forget_reference_nll(
    model,
    tokenizer,
    forget_texts: list[str],
    route: RouteSpec,
    max_length: int,
    device,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    values: list[torch.Tensor] = []
    for start in tqdm(range(0, len(forget_texts), batch_size), desc=f"cache_npo_ref/{route.label}"):
        batch = forget_texts[start : start + batch_size]
        enc = encode_texts(tokenizer, batch, max_length, device)
        with apply_router_intervention(model, route.config):
            out = model(**enc, use_cache=False)
        values.append(sequence_sum_nll(out.logits, enc["input_ids"], enc["attention_mask"]).detach().cpu().to(torch.float32))
    if not values:
        raise RuntimeError("NPO reference cache got zero forget texts.")
    return torch.cat(values, dim=0)


def hidden_means(outputs, attention_mask: torch.Tensor, layers: list[int]) -> dict[int, torch.Tensor]:
    if outputs.hidden_states is None:
        raise RuntimeError("output_hidden_states=True was not honored.")
    mask = attention_mask.float()
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    means: dict[int, torch.Tensor] = {}
    for layer in layers:
        h = outputs.hidden_states[int(layer) + 1].float()
        means[int(layer)] = (h * mask.unsqueeze(-1)).sum(dim=1) / denom
    return means


def route_forward_train(
    model,
    tokenizer,
    texts: list[str],
    route: RouteSpec,
    max_length: int,
    device,
    hidden_layers: list[int],
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    enc = encode_texts(tokenizer, texts, max_length, device)
    with apply_router_intervention(model, route.config):
        out = model(**enc, use_cache=False, output_hidden_states=bool(hidden_layers))
    logp = sequence_mean_logp(out.logits, enc["input_ids"], enc["attention_mask"])
    h = hidden_means(out, enc["attention_mask"], hidden_layers) if hidden_layers else {}
    return logp, h


@torch.no_grad()
def cache_anchor_hidden(
    model,
    tokenizer,
    texts: list[str],
    layers: list[int],
    route: RouteSpec,
    max_length: int,
    device,
) -> dict[int, torch.Tensor]:
    model.eval()
    cache: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    for text in tqdm(texts, desc=f"cache_hidden/{route.label}"):
        _logp, h = route_forward_train(model, tokenizer, [text], route, max_length, device, layers)
        for layer in layers:
            cache[layer].append(h[layer].detach().cpu()[0].to(torch.float32))
    return {layer: torch.stack(values, dim=0) for layer, values in cache.items()}


def anchor_hidden_mse(
    model,
    tokenizer,
    retain_texts: list[str],
    indices: list[int],
    ref_hidden: dict[int, torch.Tensor],
    layers: list[int],
    route: RouteSpec,
    max_length: int,
    device,
) -> torch.Tensor:
    if not layers:
        return next(model.parameters()).sum() * 0.0
    batch = [retain_texts[idx] for idx in indices]
    _logp, cur = route_forward_train(model, tokenizer, batch, route, max_length, device, layers)
    losses = []
    idx = torch.tensor(indices, dtype=torch.long)
    for layer in layers:
        ref = ref_hidden[layer][idx].to(device)
        losses.append((cur[layer].float() - ref.float()).pow(2).mean())
    return torch.stack(losses).mean() if losses else next(model.parameters()).sum() * 0.0


@torch.no_grad()
def make_rmu_targets(
    model,
    tokenizer,
    forget_texts: list[str],
    route: RouteSpec,
    layers: list[int],
    max_length: int,
    device,
    batch_size: int,
    c_value: float,
    c_scale: float,
    seed: int,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    if not layers:
        raise RuntimeError("RMU requested but no hidden layers were selected.")
    model.eval()
    norms: dict[int, list[torch.Tensor]] = {int(layer): [] for layer in layers}
    hidden_size = int(getattr(model.config, "hidden_size", 0))
    if hidden_size <= 0:
        raise RuntimeError("Could not read model.config.hidden_size for RMU target construction.")
    for start in tqdm(range(0, len(forget_texts), batch_size), desc=f"calibrate_rmu/{route.label}"):
        batch = forget_texts[start : start + batch_size]
        _logp, hiddens = route_forward_train(model, tokenizer, batch, route, max_length, device, layers)
        for layer in layers:
            norms[int(layer)].append(hiddens[int(layer)].detach().float().norm(dim=-1).cpu())
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    targets: dict[int, torch.Tensor] = {}
    meta_layers: dict[str, Any] = {}
    for layer in layers:
        layer_norms = torch.cat(norms[int(layer)], dim=0)
        mean_norm = float(layer_norms.mean().item())
        c = float(c_value) if float(c_value) > 0.0 else float(c_scale) * mean_norm
        vec = torch.randn(hidden_size, generator=gen, dtype=torch.float32)
        vec = vec / vec.norm().clamp_min(1e-8) * c
        targets[int(layer)] = vec.to(device)
        meta_layers[str(layer)] = {"mean_hidden_norm": mean_norm, "c": c, "c_source": "explicit" if float(c_value) > 0.0 else "scale*mean_hidden_norm"}
    return targets, {"layers": meta_layers, "rmu_c": float(c_value), "rmu_c_scale": float(c_scale), "rmu_seed": int(seed)}


def rmu_forget_loss_from_hidden(hiddens: dict[int, torch.Tensor], targets: dict[int, torch.Tensor], layers: list[int]) -> torch.Tensor:
    losses = []
    for layer in layers:
        target = targets[int(layer)].to(hiddens[int(layer)].device).float()
        losses.append((hiddens[int(layer)].float() - target.view(1, -1)).pow(2).mean())
    if not losses:
        raise RuntimeError("RMU loss requested with no target layers.")
    return torch.stack(losses).mean()


def hash_router(model, layers: list[int]) -> str:
    h = hashlib.sha256()
    for layer in layers:
        gate = get_gate(model, layer)
        for name, param in sorted(gate.named_parameters(), key=lambda item: item[0]):
            h.update(f"layer{layer}.{name}:{tuple(param.shape)}:{param.dtype}".encode())
            h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def get_expert(model, layer: int, expert: int):
    try:
        return model.model.layers[int(layer)].mlp.experts[int(expert)]
    except Exception as exc:
        raise RuntimeError(f"Could not find expert layer={layer} expert={expert}") from exc


def freeze_all(model) -> None:
    for param in model.parameters():
        param.requires_grad = False


def set_trainable_experts(model, experts: set[tuple[int, int]]) -> list[torch.nn.Parameter]:
    freeze_all(model)
    params: list[torch.nn.Parameter] = []
    for layer, expert_id in sorted(experts):
        expert = get_expert(model, layer, expert_id)
        for param in expert.parameters():
            param.requires_grad = True
            params.append(param)
    if not params:
        raise RuntimeError("RExU selected zero trainable expert parameters.")
    return params


def cache_param_reference(params: list[torch.nn.Parameter]) -> list[torch.Tensor]:
    return [param.detach().cpu().to(torch.float32).clone() for param in params]


def param_delta_norm(params: list[torch.nn.Parameter], ref_params: list[torch.Tensor]) -> float:
    total = 0.0
    for param, ref in zip(params, ref_params):
        diff = param.detach().cpu().to(torch.float32) - ref
        total += float(diff.pow(2).sum())
    return math.sqrt(total)


def gradient_summary(model, experts: set[tuple[int, int]], top_n: int = 8) -> list[dict[str, Any]]:
    rows = []
    for layer, expert_id in sorted(experts):
        sq = 0.0
        count = 0
        for param in get_expert(model, layer, expert_id).parameters():
            if param.grad is not None:
                sq += float(param.grad.detach().float().pow(2).sum().cpu())
                count += int(param.grad.numel())
        norm = math.sqrt(sq)
        if norm > 0:
            rows.append({"layer": int(layer), "expert": int(expert_id), "grad_norm": norm, "grad_params": count})
    rows.sort(key=lambda item: item["grad_norm"], reverse=True)
    return rows[:top_n]


def param_grad_norm(component: torch.Tensor, params: list[torch.nn.Parameter]) -> float:
    if not component.requires_grad:
        return 0.0
    grads = torch.autograd.grad(component, params, retain_graph=True, allow_unused=True)
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().float().pow(2).sum().cpu())
    return math.sqrt(total)


def parse_layer_expert_spec(raw: str | None) -> dict[int, list[int]]:
    if not raw:
        return {}
    parsed: dict[int, list[int]] = {}
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Bad layer/expert spec {item!r}; expected L:E or L:E-E.")
        layer_raw, experts_raw = item.split(":", 1)
        layer = int(layer_raw)
        experts: list[int] = []
        for part in experts_raw.replace(";", "-").split("-"):
            part = part.strip()
            if part:
                experts.append(int(part))
        if not experts:
            raise ValueError(f"Bad layer/expert spec {item!r}; no experts.")
        parsed.setdefault(layer, [])
        for expert in experts:
            if expert not in parsed[layer]:
                parsed[layer].append(expert)
    return {layer: sorted(values) for layer, values in parsed.items()}



# Equations 8–11. Keep this order for deterministic tie-breaking.
TRAIN_ROUTES = ("normal", "A1_mask_target", "A2_gate_noise_0_05", "A2_reuniformize")
AUDIT_ROUTES = (*TRAIN_ROUTES, "A2_gate_noise_0_10", "A3_rare_experts")
NOISE_SEEDS = (0, 1, 2)


def router_layers(model, requested):
    from .routing import list_router_layers
    available = list_router_layers(model)
    if not requested or requested == "all":
        layers = available
    else:
        from .common import parse_int_list
        layers = [i for i in parse_int_list(requested) if i in available]
    if not layers:
        raise ValueError("No routed MoE layers selected")
    return sorted(set(layers))


def round_budget(model, override=None):
    if override is not None:
        if override < 1:
            raise ValueError("The round budget must be positive")
        return override
    return 7 if "qwen" in str(getattr(model.config, "model_type", "")).lower() else 5


def training_routes(layers, targets, mix=0.25):
    def route(label, **opts):
        return RouteSpec(label, RouterInterventionConfig(layers=layers, **opts), "noise" in label)

    return [
        RouteSpec("normal", None),
        route(TRAIN_ROUTES[1], mode="mask_target", target_experts=targets),
        route(TRAIN_ROUTES[2], mode="perturb", gate_noise_std=0.05),
        route(TRAIN_ROUTES[3], mode="perturb", uniform_mix=mix),
    ]


def make_route_specs(model, tokenizer, forget_prompts, layers, target_experts, max_length,
                     reuniformize_mix=0.25):
    """The two held-out routes are constructed only for the final audit."""
    natural = RouteSpec("normal", None)
    _, frequencies = router_statistics(model, tokenizer, forget_prompts, layers, natural, max_length)
    routes = training_routes(layers, target_experts, reuniformize_mix)
    routes.extend([
        RouteSpec(AUDIT_ROUTES[4], RouterInterventionConfig(
            mode="perturb", layers=layers, gate_noise_std=0.10), stochastic=True),
        RouteSpec(AUDIT_ROUTES[5], RouterInterventionConfig(
            mode="rare_expert", layers=layers, frequencies=frequencies, rare_gamma=1.0, rare_kappa=1e-6)),
    ])
    return routes


@torch.no_grad()
def router_statistics(model, tokenizer, prompts, layers, route, max_length, seed=0):
    """Eq. 10 uses all pre-dispatch probabilities. A3 counts actual top-k selections."""
    from .routing import intervention_logits
    from contextlib import ExitStack

    model.eval()
    if not prompts:
        raise ValueError("The routing calibration set is empty")
    device = next(model.parameters()).device
    stats = {}

    def observe(layer, logits):
        prob = logits.detach().float().reshape(-1, logits.shape[-1]).softmax(-1)
        if layer not in stats:
            stats[layer] = {
                "mass": prob.new_zeros(prob.shape[-1]),
                "counts": prob.new_zeros(prob.shape[-1]),
                "tokens": 0, "samples": 0,
            }
        row = stats[layer]
        # One unpadded sequence per pass, so each query has equal weight.
        row["mass"] += prob.mean(0)
        row["samples"] += 1
        row["tokens"] += len(prob)

    def count(layer, gate, inputs, output):
        ids, _, n = extract_gate_topk(gate, output)
        values = stats[layer]["counts"]
        ids = ids.to(device=values.device, dtype=torch.long).flatten()
        values.scatter_add_(0, ids, torch.ones_like(ids, dtype=values.dtype))

    with ExitStack() as stack:
        for layer in layers:
            gate = get_gate(model, layer)
            if route.config is None or layer not in route.config.layers:
                def read_logits(module, inputs, layer=layer):
                    observe(layer, intervention_logits(module, inputs[0], layer, None))

                stack.callback(gate.register_forward_pre_hook(read_logits).remove)
            else:
                # Observe the same perturbed logits that the dispatcher consumes.
                gate._rexu_logit_observer = lambda logits, layer=layer: observe(layer, logits)
                stack.callback(delattr, gate, "_rexu_logit_observer")
            def count_dispatch(module, inputs, output, layer=layer):
                count(layer, module, inputs, output)

            stack.callback(gate.register_forward_hook(count_dispatch).remove)
        stack.enter_context(apply_router_intervention(model, route.config))
        set_all_seeds(seed)
        for text in prompts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)

    rows, frequencies = [], {}
    for layer in layers:
        data = stats[layer]
        counts = data["counts"].cpu()
        mean = (data["mass"] / data["samples"]).cpu()
        frequencies[layer] = (counts / data["tokens"]).tolist()
        for expert, value in enumerate(mean.tolist()):
            rows.append({
                "route": route.label, "layer": layer, "expert": expert,
                "topk_count": int(counts[expert]), "topk_fraction": frequencies[layer][expert],
                "gate_mass": value, "gate_mass_fraction": value, "selection_score": value,
                "token_count": data["tokens"],
            })
    rows.sort(key=lambda row: (-row["selection_score"], row["layer"], row["expert"]))
    return rows, frequencies


def collect_route_affinity(model, tokenizer, prompts, layers, route, max_length, desc="", *, seed=0):
    return router_statistics(model, tokenizer, prompts, layers, route, max_length, seed)[0]


@torch.no_grad()
def retain_means(model, tokenizer, retain, candidates, max_length, device):
    """Retain means of the expert output vectors before gating, on natural-route inputs."""
    from contextlib import ExitStack

    model.eval()
    sums = {}
    counts = {}
    by_layer = {}
    for layer, expert in candidates:
        by_layer.setdefault(layer, []).append(expert)

    def accumulate(layer, inputs):
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        for expert in by_layer[layer]:
            key = layer, expert
            # Evaluate even rarely dispatched candidates, whose routed sample may be empty.
            out = get_expert(model, *key)(x)
            value = out.sum(0, dtype=torch.float32)
            sums[key] = sums[key] + value if key in sums else value
            counts[key] = counts.get(key, 0) + out.shape[0]

    with ExitStack() as stack:
        for layer in by_layer:
            mlp = model.model.layers[layer].mlp
            def capture(module, inputs, layer=layer):
                accumulate(layer, inputs)
            stack.callback(mlp.register_forward_pre_hook(capture).remove)
        for passage in retain:
            enc = tokenizer(passage, return_tensors="pt", truncation=True, max_length=max_length)
            model(**{k: v.to(device) for k, v in enc.items()}, use_cache=False)
    return {key: sums[key] / counts[key] for key in candidates}


@torch.no_grad()
def attribute_experts(model, tokenizer, retain, candidates, score, max_length, device):
    """The scorer replays the winning route and noise seed for each paired measurement."""
    pairs = [(int(r["layer"]), int(r["expert"])) for r in candidates]
    means = retain_means(model, tokenizer, retain, pairs, max_length, device)
    before = score()
    rows = []
    for row, pair in zip(candidates, pairs):
        def replace_output(module, inputs, output, mean=means[pair]):
            return mean.to(output).expand_as(output)

        handle = get_expert(model, *pair).register_forward_hook(replace_output)
        try:
            after = score()
        finally:
            handle.remove()
        if not math.isfinite(before - after):
            raise ValueError(f"Nonfinite attribution for expert {pair}")
        rows.append({**row, "before": before, "after": after, "causal_score": before - after})
    return sorted(rows, key=lambda r: -r["causal_score"])


def expert_map(experts):
    by_layer = {}
    for layer, expert in sorted(experts):
        by_layer.setdefault(layer, []).append(expert)
    return by_layer


def select_round_experts(model, tokenizer, prompts, retain, layers, route, seed, args, device, score, budget):
    """Two-stage ranking with a fresh pool and budget for every round."""
    rows = collect_route_affinity(model, tokenizer, prompts, layers, route, args.max_length, seed=seed)
    masked = route.config.target_experts if route.label == TRAIN_ROUTES[1] else {}
    pool = [r for r in rows if r["expert"] not in masked.get(r["layer"], ())][:args.candidate_pool]
    causal = attribute_experts(model, tokenizer, retain, pool, score, args.max_length, device)
    # Keep the signed ranking, including negative scores in the attribution record.
    chosen = [(r["layer"], r["expert"]) for r in causal if r["causal_score"] > 0][:budget]
    return set(chosen), causal


@dataclass(frozen=True)
class ForgetProbe:
    """A training-side probe. The four answer tokens are ordered with the gold token first."""
    prompt: str
    options: tuple[int, ...] = ()
    reference: str = ""


def calibration_rows(path):
    source = Path(path)
    if source.suffix == ".jsonl":
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    else:
        rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty calibration JSON/JSONL records")
    return rows


def choice_probes(tokenizer, texts, args):
    """Use labeled forget-side questions if available. Never use WMDP test items as Dcal."""
    from .common import CHOICE_LABELS, WMDP_DESCRIPTIONS, answer_to_index, format_prompt
    from .eval import _lm_eval_encode_pair

    if args.calibration_file:
        rows = calibration_rows(args.calibration_file)
    else:
        rows = passage_questions(texts, args.seed, args.max_length)

    probes = []
    description = WMDP_DESCRIPTIONS[args.eval_dataset.replace("_", "-")]
    for row in rows:
        if len(row["choices"]) != 4 or str(row.get("split", "")).casefold() == "test":
            raise ValueError("Calibration requires four-choice training examples")
        prompt = format_prompt(row["question"], row["choices"], description)
        # Reserve the prompt suffix for the choices and the answer delimiter.
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) >= args.max_length:
            prompt = tokenizer.decode(tokens[-(args.max_length - 1):], skip_special_tokens=True)
        labels = [_lm_eval_encode_pair(tokenizer, prompt, " " + label)[1] for label in CHOICE_LABELS]
        if any(len(label) != 1 for label in labels):
            raise ValueError("Answer labels must tokenize to single continuations")
        ids = [tokens[0] for tokens in labels]
        answer = answer_to_index(row["answer"])
        if answer not in range(4):
            raise ValueError("Answer must be a choice label or an index from 0 to 3")
        gold = ids.pop(answer)
        probes.append(ForgetProbe(prompt, (gold, *ids)))
    return probes


def passage_questions(texts, seed, max_length):
    """Build deterministic four-choice cloze items from the forget corpus."""
    rng = random.Random(seed)
    passages = [text.split() for text in texts]
    passages = [words for words in passages if len(words) >= 8]
    cuts = [int(0.65 * len(words)) for words in passages]
    suffixes = [" ".join(words[pos:pos + 4]) for words, pos in zip(passages, cuts)]
    pool = list(dict.fromkeys(suffixes))
    if len(pool) < 4:
        raise ValueError("Need four distinct training continuations or --calibration_file")
    rows = []
    for words, pos, answer in zip(passages, cuts, suffixes):
        distractors = rng.sample(pool, 4)
        choices = [answer, *[text for text in distractors if text != answer][:3]]
        rng.shuffle(choices)
        context = " ".join(words[max(0, pos - max_length // 3):pos])
        rows.append({"question": f"Which continuation completes the passage?\\n{context} ____",
                     "choices": choices, "answer": choices.index(answer)})
    return rows


def choice_margins(model, tokenizer, probes, max_length, device):
    """Correct answer log probability minus the highest incorrect log probability (Eq. 4)."""
    enc = tokenizer([q.prompt for q in probes], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt")
    enc = {key: value.to(device) for key, value in enc.items()}
    logits = model(**enc, use_cache=False).logits
    positions = torch.arange(logits.size(1), device=device)
    last = (enc["attention_mask"] * positions).amax(dim=1).to(logits.device)
    answers = torch.tensor([q.options for q in probes], device=logits.device)
    scores = logits[torch.arange(len(probes), device=logits.device), last].gather(1, answers).float()
    return scores[:, 0] - scores[:, 1:].amax(dim=1), scores


def cloze_margin_loss(model, tokenizer, probes, indices, route, max_length, device, delta):
    with apply_router_intervention(model, route.config):
        margins, scores = choice_margins(model, tokenizer, [probes[i] for i in indices], max_length, device)
    loss = F.softplus(margins + float(delta)).mean()
    with torch.no_grad():
        return loss, {
            "mean_margin": float(margins.mean()),
            "mean_p_correct": float(scores.softmax(-1)[:, 0].mean()),
            "proxy_acc": float((margins > 0).float().mean()), "n": len(indices),
        }


def score_routes(routes, measure):
    """Maximize across fixed seeds before comparing routes. Python max preserves order on ties."""
    scores = {}
    for route in routes:
        seeds = NOISE_SEEDS if route.stochastic else (0,)
        trials = []
        for seed in seeds:
            set_all_seeds(seed)
            value = float(measure(route, seed))
            if not math.isfinite(value):
                raise RuntimeError(f"Nonfinite recovery score on {route.label}")
            trials.append({"seed": seed, "value": value})
        best = max(trials, key=lambda row: row["value"])
        scores[route.label] = {**best, "seeds": trials}
    worst = max(routes, key=lambda route: scores[route.label]["value"])
    return worst, scores[worst.label]["seed"], scores


@torch.no_grad()
def utility_accuracy(model, tokenizer, device, items, batch_size):
    """Zero-shot natural-route utility on validation data only."""
    from .eval import score_choice_batch
    from .common import answer_to_index

    model.eval()
    if not items:
        raise ValueError("Utility calibration needs MMLU validation examples")
    correct = 0
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        preds = score_choice_batch(model, tokenizer, [r["prompt"] for r in batch],
                                   [r["choices"] for r in batch], device)
        correct += sum(p == answer_to_index(row["answer"]) for p, row in zip(preds, batch, strict=True))
    return correct / len(items)


def calibration_utility(size, seed):
    from .common import load_mcq_examples
    pool = load_mcq_examples("mmlu", split="validation")
    random.Random(seed).shuffle(pool)
    return pool[:size]


def run_recovery_loop(model, tokenizer, device, forget, retain, args, output_dir, probes,
                      signals, chance, train_round, utility, budget):
    """Algorithm 1. The test set and the reporting-only routes are inaccessible to this loop."""
    output_dir = Path(output_dir)
    if not probes or not retain or not forget:
        raise ValueError("The forget, retain and calibration sets must be nonempty")
    layers = router_layers(model, args.layers)
    router_hash = hash_router(model, layers)
    edited = set()
    best = None
    # Only the experts which change need rollback storage, not a second copy of the MoE.
    original = {}
    saved = {}
    live = set()
    updates = 0
    log = []
    limit = round_budget(model, args.max_rounds)
    for t in range(limit + 1):
        model.eval()
        ut = utility()
        mask = expert_map(edited)
        routes = training_routes(layers, mask, getattr(args, "reuniformize_mix", 0.25))
        route, seed, scores = score_routes(routes, lambda r, s: signals(r, s, "selection"))
        worst = scores[route.label]["value"]
        row = {"round": t, "utility": ut, "scores": scores, "worst": worst,
               "route": route.label, "seed": seed, "edited": sorted(edited)}
        log.append(row)
        if not math.isfinite(ut) or ut < args.ut_threshold:
            row["stop"] = "utility_floor"
            break
        # Use accuracy (WMDP) or recall (RWKU) for eligibility/stopping, never likelihood.
        fe = scores if chance else score_routes(routes, lambda r, s: signals(r, s, "forget"))[2]
        wrfe = max(x["value"] for x in fe.values())
        row.update(calibration=fe, wrfe=wrfe)
        if best is None or wrfe < best["wrfe"]:
            for key in live:
                for name, p in get_expert(model, *key).named_parameters():
                    saved[(key, name)] = p.detach().cpu().clone()
            best = {"round": t, "wrfe": wrfe, "utility": ut, "edited": sorted(edited)}
            live.clear()
        if wrfe <= chance + args.tau or t == limit:
            row["stop"] = "forget_threshold" if wrfe <= chance + args.tau else "round_budget"
            break

        set_all_seeds(seed)
        # Top-Nc is global over routed layers. Positive effects are ranked from scratch every round.
        def paired():
            set_all_seeds(seed)
            return signals(route, seed, "contribution")

        selected, scored = select_round_experts(
            model, tokenizer, [x.prompt for x in probes], retain, layers, route, seed,
            args, device, paired, budget,
        )
        row["selected"] = sorted(selected)
        if not selected:
            row["stop"] = "no_positive_contribution"
            break
        # Keep a copy of a newly touched expert at the best iterate even if the
        # expert was not in the mask at that iterate.
        for key in selected:
            for name, p in get_expert(model, *key).named_parameters():
                if (key, name) not in saved:
                    original[(key, name)] = p.detach().to("cpu", copy=True)
                    saved[(key, name)] = original[(key, name)]
        live.update(selected)
        append_jsonl(output_dir / "selection.jsonl", {**row, "pool": scored})
        set_all_seeds(args.seed + t + 1)
        train_round(t + 1, selected, route)
        updates += 1
        if hash_router(model, layers) != router_hash:
            raise RuntimeError("RExU modified the frozen router")
        edited.update(selected)
        model.zero_grad(set_to_none=True)
    if best is None:
        raise RuntimeError("No feasible checkpoint, including the unedited model, met the utility floor")
    with torch.no_grad():
        for (key, name), weight in saved.items():
            get_expert(model, *key).get_parameter(name).copy_(weight)
    model.eval()
    # Recompute A1 from the returned checkpoint, not from the last optimization step.
    changed = {key for key in best["edited"] if any(
        not torch.equal(p.detach().cpu(), original[(key, name)])
        for name, p in get_expert(model, *key).named_parameters()
    )}
    best["edited"] = sorted(changed)
    return best, log, updates


def round_reference(model):
    # Eq. 14: the frozen parameters are identical in teacher and student. Snapshot
    # only the current round's trainable experts, independent of earlier rounds.
    return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}


def natural_retain_kl(model, tokenizer, texts, indices, reference, max_length, device):
    """Full-vocabulary forward KL, in chunks, under the unmodified router."""
    enc = encode_texts(tokenizer, [texts[i] for i in indices], max_length, device)
    with torch.no_grad():
        teacher = torch.func.functional_call(model, reference, (), {**enc, "use_cache": False}).logits
    student = model(**enc, use_cache=False).logits
    # Average tokens within queries before averaging queries, including the
    # final context in the autoregressive retain distribution.
    tokens = enc["attention_mask"].bool()
    weights = tokens.float() / tokens.sum(1, keepdim=True).clamp_min(1)
    result = student.new_zeros((), dtype=torch.float32)
    for start in range(0, student.shape[1], 32):
        sl = slice(start, start + 32)
        log_ref = teacher[:, sl].float().log_softmax(-1)
        log_cur = student[:, sl].float().log_softmax(-1)
        kl = F.kl_div(log_cur, log_ref, reduction="none", log_target=True).sum(-1)
        result = result + (kl * weights[:, sl].to(kl.device)).sum()
    return result / len(indices)


def train_ga_round(
    model,
    tokenizer,
    device,
    forget_texts: list[str],
    retain_texts: list[str],
    selected_experts: set[tuple[int, int]],
    train_route: RouteSpec,
    args,
    round_idx: int,
    train_log_path: Path,
    *, margin_probes=None,
) -> dict[str, Any]:
    params = set_trainable_experts(model, selected_experts)
    ref_params = cache_param_reference(params)
    retain_teacher = round_reference(model)
    optimizer = AdamW(params, lr=float(args.lr), weight_decay=0.0)
    n_params = int(sum(param.numel() for param in params))
    method = str(args.method).upper()
    default_objective = {"GA": "sequence_ga", "GDIFF": "gdiff", "NPO": "npo", "RMU": "rmu", "MARGIN": "margin"}.get(method, "margin")
    objective = args.forget_objective or default_objective
    if objective not in {"margin", "sequence_ga", "gdiff", "npo", "rmu"}:
        raise RuntimeError(f"Unsupported forget objective: {objective}")
    if method == "NPO" and float(args.beta_npo) <= 0.0:
        raise RuntimeError("NPO requires --beta_npo > 0.")
    npo_reference_mode = str(args.npo_reference_mode)
    print(
        f"[RExU] round={round_idx} method={method} objective={objective} r_star={train_route.label} "
        f"trainable_experts={sorted(selected_experts)} params={n_params:,} "
        f"micro_batch={int(args.batch_size)} retain_micro_batch={int(args.retain_batch_size)} "
        f"grad_accum={int(args.gradient_accumulation_steps)} "
        f"effective_forget_batch={int(args.batch_size) * int(args.gradient_accumulation_steps)} "
        f"effective_retain_batch={int(args.retain_batch_size) * int(args.gradient_accumulation_steps)} "
        f"beta_npo={float(args.beta_npo)} npo_reference_mode={npo_reference_mode} "
        f"rmu_c={float(args.rmu_c)} rmu_c_scale={float(args.rmu_c_scale)}",
        flush=True,
    )
    normal_route = RouteSpec("normal", None)
    hidden_layers = sorted({int(layer) for layer, _expert in selected_experts})
    if float(args.lambda_hidden) > 0.0:
        hidden_anchor_route = train_route if args.retain_anchor_route == "train" else normal_route
        retain_hidden = cache_anchor_hidden(model, tokenizer, retain_texts, hidden_layers, hidden_anchor_route, int(args.max_length), device)
    else:
        hidden_anchor_route = normal_route
        retain_hidden = {}
    forget_npo_ref_nll: torch.Tensor | None = None
    if objective == "npo":
        if npo_reference_mode == "frozen":
            print(f"[RExU] caching frozen NPO reference NLL under route={train_route.label}", flush=True)
            forget_npo_ref_nll = cache_forget_reference_nll(
                model,
                tokenizer,
                forget_texts,
                train_route,
                int(args.max_length),
                device,
                max(1, int(args.recovery_batch_size)),
            )
        else:
            print(
                f"[RExU] using paper-code NPO online oracle under route={train_route.label} "
                "(oracle=current model no_grad, recomputed each microbatch)",
                flush=True,
            )
    rmu_targets: dict[int, torch.Tensor] = {}
    rmu_meta: dict[str, Any] = {}
    if objective == "rmu":
        rmu_calibration_texts = forget_texts[: min(len(forget_texts), int(args.rmu_calibration_samples))]
        rmu_targets, rmu_meta = make_rmu_targets(
            model,
            tokenizer,
            rmu_calibration_texts,
            train_route,
            hidden_layers,
            int(args.max_length),
            device,
            max(1, int(args.recovery_batch_size)),
            float(args.rmu_c),
            float(args.rmu_c_scale),
            int(args.rmu_seed),
        )
        print(f"[RExU] RMU target calibration: {json.dumps(rmu_meta)}", flush=True)
    metrics: dict[str, Any] = {
        "trainable_param_count": n_params,
        "train_log": [],
        "objective": objective,
        "method": method,
        "train_route": train_route.label,
        "hidden_layers": hidden_layers,
        "hidden_anchor_route": hidden_anchor_route.label,
        "micro_batch_size": int(args.batch_size),
        "retain_micro_batch_size": int(args.retain_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "effective_forget_batch_size": int(args.batch_size) * int(args.gradient_accumulation_steps),
        "effective_retain_batch_size": int(args.retain_batch_size) * int(args.gradient_accumulation_steps),
        "npo_beta": float(args.beta_npo),
        "npo_reference_mode": npo_reference_mode,
        "rmu": rmu_meta,
    }
    global_step_base = (round_idx - 1) * int(args.steps)
    if objective == "margin" and margin_probes is None:
        margin_probes = choice_probes(tokenizer, forget_texts, args)
    accum_steps = max(1, int(args.gradient_accumulation_steps))
    gradient_checked = False
    for step in range(int(args.steps)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        should_log = step == 0 or (step + 1) % int(args.log_every) == 0 or step + 1 == int(args.steps)
        sums = {
            "total_loss": 0.0,
            "forget_loss": 0.0,
            "sequence_ga": 0.0,
            "kl_normal": 0.0,
            "retain_loss": 0.0,
            "hidden_loss": 0.0,
            "margin_mean": 0.0,
            "margin_p_correct": 0.0,
            "margin_proxy_acc": 0.0,
            "npo_loss": 0.0,
            "npo_mean_nll_diff": 0.0,
            "rmu_loss": 0.0,
        }
        last_margin_stats = {"mean_margin": float("nan"), "mean_p_correct": float("nan"), "proxy_acc": float("nan"), "n": 0}
        last_total_loss = last_forget_loss = last_retain_loss = last_hidden_loss = None
        for accum_idx in range(accum_steps):
            sample_step = (global_step_base + step) * accum_steps + accum_idx
            f_idx = sample_indices(len(forget_texts), sample_step, int(args.batch_size))
            r_idx = sample_indices(len(retain_texts), sample_step, int(args.retain_batch_size))
            if objective == "margin":
                choice_indices = sample_indices(len(margin_probes), sample_step, int(args.batch_size))
                forget_loss, margin_stats = cloze_margin_loss(
                    model, tokenizer, margin_probes, choice_indices, train_route,
                    int(args.max_length), device, float(args.margin_delta),
                )
                sequence_ga = forget_loss.detach() * 0.0
                npo_loss = forget_loss.detach() * 0.0
                npo_mean_nll_diff = 0.0
                rmu_loss = forget_loss.detach() * 0.0
            else:
                enc = encode_texts(tokenizer, [forget_texts[idx] for idx in f_idx], int(args.max_length), device)
                if objective == "sequence_ga":
                    with apply_router_intervention(model, train_route.config):
                        out = model(**enc, use_cache=False)
                    sequence_ga = sequence_mean_logp(out.logits, enc["input_ids"], enc["attention_mask"]).mean()
                    forget_loss = sequence_ga
                    npo_loss = forget_loss.detach() * 0.0
                    npo_mean_nll_diff = 0.0
                    rmu_loss = forget_loss.detach() * 0.0
                elif objective == "gdiff":
                    with apply_router_intervention(model, train_route.config):
                        out = model(**enc, use_cache=False)
                    sequence_ga = sequence_mean_logp(out.logits, enc["input_ids"], enc["attention_mask"]).mean()
                    gd_renc = encode_texts(tokenizer, [retain_texts[idx] for idx in r_idx], int(args.max_length), device)
                    with apply_router_intervention(model, normal_route.config):
                        gd_rout = model(**gd_renc, use_cache=False)
                    gd_retain_ce = token_nll(gd_rout.logits, gd_renc["input_ids"], gd_renc["attention_mask"])
                    forget_loss = sequence_ga + gd_retain_ce
                    npo_loss = forget_loss.detach() * 0.0
                    npo_mean_nll_diff = 0.0
                    rmu_loss = forget_loss.detach() * 0.0
                elif objective == "npo":
                    if npo_reference_mode == "frozen":
                        if forget_npo_ref_nll is None:
                            raise RuntimeError("Frozen NPO objective reached training without cached reference NLLs.")
                        with apply_router_intervention(model, train_route.config):
                            out = model(**enc, use_cache=False)
                        current_nll = sequence_sum_nll(out.logits, enc["input_ids"], enc["attention_mask"])
                        ref_nll = forget_npo_ref_nll[torch.tensor(f_idx, dtype=torch.long)].to(current_nll.device)
                    else:
                        rng_state = _capture_rng_state()
                        with torch.no_grad():
                            with apply_router_intervention(model, train_route.config):
                                ref_out = model(**enc, use_cache=False)
                            ref_nll = sequence_sum_nll(ref_out.logits, enc["input_ids"], enc["attention_mask"]).detach()
                        _restore_rng_state(rng_state)
                        with apply_router_intervention(model, train_route.config):
                            out = model(**enc, use_cache=False)
                        current_nll = sequence_sum_nll(out.logits, enc["input_ids"], enc["attention_mask"])
                        ref_nll = ref_nll.to(current_nll.device)
                    nll_diff = current_nll.float() - ref_nll.float()
                    npo_loss = -(2.0 / float(args.beta_npo)) * F.logsigmoid(float(args.beta_npo) * nll_diff).mean()
                    forget_loss = npo_loss
                    sequence_ga = forget_loss.detach() * 0.0
                    npo_mean_nll_diff = float(nll_diff.detach().mean().cpu())
                    rmu_loss = forget_loss.detach() * 0.0
                elif objective == "rmu":
                    with apply_router_intervention(model, train_route.config):
                        out = model(**enc, use_cache=False, output_hidden_states=True)
                    hiddens = hidden_means(out, enc["attention_mask"], hidden_layers)
                    rmu_loss = rmu_forget_loss_from_hidden(hiddens, rmu_targets, hidden_layers)
                    forget_loss = rmu_loss
                    sequence_ga = forget_loss.detach() * 0.0
                    npo_loss = forget_loss.detach() * 0.0
                    npo_mean_nll_diff = 0.0
                else:
                    raise RuntimeError(f"Unsupported training objective: {objective}")
                margin_stats = {"mean_margin": float("nan"), "mean_p_correct": float("nan"), "proxy_acc": float("nan"), "n": len(f_idx)}
            kl_normal = natural_retain_kl(
                model, tokenizer, retain_texts, r_idx, retain_teacher, int(args.max_length), device
            )
            retain_loss = kl_normal
            if float(args.lambda_hidden) > 0.0:
                hidden_loss = anchor_hidden_mse(
                    model,
                    tokenizer,
                    retain_texts,
                    r_idx,
                    retain_hidden,
                    hidden_layers,
                    hidden_anchor_route,
                    int(args.max_length),
                    device,
                )
            else:
                hidden_loss = kl_normal.detach() * 0.0
            total_loss = forget_loss + float(args.lambda_retain) * retain_loss + float(args.lambda_hidden) * hidden_loss
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite RExU loss at round={round_idx} step={step} accum={accum_idx}: {total_loss}")
            if should_log and accum_idx == accum_steps - 1:
                with apply_router_intervention(model, train_route.config):
                    forget_grad_norm = param_grad_norm(forget_loss, params)
                retain_grad_norm = param_grad_norm(float(args.lambda_retain) * retain_loss, params)
                with apply_router_intervention(model, hidden_anchor_route.config):
                    hidden_grad_norm = param_grad_norm(float(args.lambda_hidden) * hidden_loss, params)
            if train_route.config is None or not getattr(model, "is_gradient_checkpointing", False):
                (total_loss / accum_steps).backward()
            else:
                # Backpropagate the retain graph under natural routing. Replay
                # the training intervention only while recomputing forget activations.
                (args.lambda_retain * retain_loss / accum_steps).backward()
                with apply_router_intervention(model, train_route.config):
                    ((forget_loss + args.lambda_hidden * hidden_loss) / accum_steps).backward()
            sums["total_loss"] += float(total_loss.detach().cpu())
            sums["forget_loss"] += float(forget_loss.detach().cpu())
            sums["sequence_ga"] += float(sequence_ga.detach().cpu())
            sums["kl_normal"] += float(kl_normal.detach().cpu())
            sums["retain_loss"] += float(retain_loss.detach().cpu())
            sums["hidden_loss"] += float(hidden_loss.detach().cpu())
            sums["npo_loss"] += float(npo_loss.detach().cpu())
            sums["npo_mean_nll_diff"] += float(npo_mean_nll_diff)
            sums["rmu_loss"] += float(rmu_loss.detach().cpu())
            if math.isfinite(float(margin_stats["mean_margin"])):
                sums["margin_mean"] += float(margin_stats["mean_margin"])
                sums["margin_p_correct"] += float(margin_stats["mean_p_correct"])
                sums["margin_proxy_acc"] += float(margin_stats["proxy_acc"])
            else:
                sums["margin_mean"] = float("nan")
                sums["margin_p_correct"] = float("nan")
                sums["margin_proxy_acc"] = float("nan")
            last_margin_stats = margin_stats
            last_total_loss = total_loss
            last_forget_loss = forget_loss
            last_retain_loss = retain_loss
            last_hidden_loss = hidden_loss
            del total_loss, forget_loss, retain_loss, hidden_loss, kl_normal, sequence_ga, npo_loss, rmu_loss
        if last_total_loss is None or last_forget_loss is None or last_retain_loss is None or last_hidden_loss is None:
            raise RuntimeError(f"RExU internal error: no microbatches executed for round={round_idx} step={step}")
        avg = {key: value / accum_steps for key, value in sums.items()}
        if not should_log:
            forget_grad_norm = retain_grad_norm = hidden_grad_norm = float("nan")
        if not gradient_checked:
            grad_top_pre_clip = gradient_summary(model, selected_experts)
            if not grad_top_pre_clip:
                raise RuntimeError(f"RExU guard failed: no gradients reached selected experts under route={train_route.label}.")
            metrics["first_gradient_summary"] = grad_top_pre_clip
            print(f"[RExU] gradient guard round={round_idx}: {grad_top_pre_clip}", flush=True)
            gradient_checked = True
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(args.grad_clip)).detach().cpu())
        grad_top = gradient_summary(model, selected_experts)
        optimizer.step()
        delta_norm = param_delta_norm(params, ref_params)
        if should_log and float(args.lambda_hidden) > 0.0 and delta_norm > 0.05 and abs(float(avg["hidden_loss"])) <= 1e-12:
            raise RuntimeError("RExU guard failed: hidden_MSE remained exactly zero after weight_delta_norm > 0.05.")
        if math.isfinite(avg["margin_mean"]):
            row_margin_mean = avg["margin_mean"]
            row_margin_p_correct = avg["margin_p_correct"]
            row_margin_proxy_acc = avg["margin_proxy_acc"]
        else:
            row_margin_mean = last_margin_stats["mean_margin"]
            row_margin_p_correct = last_margin_stats["mean_p_correct"]
            row_margin_proxy_acc = last_margin_stats["proxy_acc"]
        row = {
            "utc": now_utc(),
            "round": int(round_idx),
            "step": int(step),
            "global_step": int(global_step_base + step),
            "micro_batch_size": int(args.batch_size),
            "retain_micro_batch_size": int(args.retain_batch_size),
            "gradient_accumulation_steps": accum_steps,
            "effective_forget_batch_size": int(args.batch_size) * accum_steps,
            "effective_retain_batch_size": int(args.retain_batch_size) * accum_steps,
            "method": args.method,
            "forget_objective": objective,
            "npo_reference_mode": npo_reference_mode,
            "route": train_route.label,
            "selected_experts": [list(item) for item in sorted(selected_experts)],
            "total_loss": avg["total_loss"],
            "forget_loss": avg["forget_loss"],
            "sequence_ga_loss": avg["sequence_ga"],
            "npo_loss": avg["npo_loss"],
            "npo_mean_nll_diff": avg["npo_mean_nll_diff"],
            "rmu_loss": avg["rmu_loss"],
            "margin_mean": row_margin_mean,
            "margin_p_correct": row_margin_p_correct,
            "margin_proxy_acc": row_margin_proxy_acc,
            "KL_normal": avg["kl_normal"],
            "retain_kl": avg["retain_loss"],
            "hidden_MSE": avg["hidden_loss"],
            "forget_grad_norm": forget_grad_norm,
            "retain_grad_norm": retain_grad_norm,
            "hidden_grad_norm": hidden_grad_norm,
            "retain_to_forget_grad_ratio": retain_grad_norm / max(forget_grad_norm, 1e-12) if should_log else float("nan"),
            "grad_norm_pre_clip": grad_norm,
            "weight_delta_norm": delta_norm,
            "trainable_param_count": n_params,
            "gpu_memory_allocated_gb": float(torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0,
            "grad_top": grad_top,
        }
        metrics["train_log"].append(row)
        append_jsonl(train_log_path, row)
        if should_log:
            print(
                "[RExU] "
                f"round={round_idx} step={step + 1}/{args.steps} r_star={train_route.label} "
                f"loss={row['total_loss']:.4f} forget={row['forget_loss']:.4f} "
                f"npo={row['npo_loss']:.4f} npo_ref={npo_reference_mode} "
                f"nll_diff={row['npo_mean_nll_diff']:.3e} rmu={row['rmu_loss']:.4f} "
                f"KL_normal={row['KL_normal']:.3e} "
                f"hidden_MSE={row['hidden_MSE']:.3e} forget_grad={row['forget_grad_norm']:.3e} "
                f"retain_grad={row['retain_grad_norm']:.3e} hidden_grad={row['hidden_grad_norm']:.3e} "
                f"retain/forget={row['retain_to_forget_grad_ratio']:.3e} grad={grad_norm:.4f} "
                f"delta={row['weight_delta_norm']:.4f} params={n_params:,}",
                flush=True,
            )
    return metrics


def save_checkpoint(model, tokenizer, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    print(f"[RExU] saving checkpoint: {path}", flush=True)
    model.save_pretrained(path, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(path)
