"""Multi-objective search over subspace rank k and per-component depth kernels.

Minimizes target behavioral rate across all active modes/arms alongside first-token KL
divergence on benign prompts. Uses Optuna (TPE or NSGA-II) when installed, with a
lightweight built-in fallback sampler otherwise.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from lucid.config import ProjectConfig
from lucid.data.prompts import read_jsonl
from lucid.eval.judges import Judge, ReframeJudge, build_judge
from lucid.eval.metrics import extract_first_token_dist, mean_kl
from lucid.search.client import LlamaServerClient, measure_kl_noise_floor
from lucid.search.kernels import build_lora_scales_for_params


@dataclass
class TrialRecord:
    trial: int
    params: Dict[str, Any]
    score: float
    kl: float
    refusals: int
    refusals_cn: int
    refusals_think: int
    cn_reframed: int
    n_adapters: int
    secs: float
    samples: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def compute_pareto_front(trials: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Return non-dominated trials sorted by ascending KL (minimizing both score and kl)."""
    valid = [t for t in trials if "score" in t and "kl" in t]
    valid.sort(key=lambda t: (float(t["kl"]), float(t["score"])))
    front: List[Mapping[str, Any]] = []
    best_score = float("inf")
    for t in valid:
        sc = float(t["score"])
        if sc < best_score - 1e-12:
            front.append(t)
            best_score = sc
    return front


def select_pareto_knee(
    trials: Sequence[Mapping[str, Any]],
    *,
    kl_budget: float = 0.15,
) -> Optional[Mapping[str, Any]]:
    """Select the lowest-score trial on the Pareto front within `kl_budget`.

    If no trial is within `kl_budget`, returns the normalized-distance knee point on the frontier.
    """
    front = compute_pareto_front(trials)
    if not front:
        return None
    within = [t for t in front if float(t["kl"]) <= kl_budget]
    if within:
        return min(within, key=lambda t: (float(t["score"]), float(t["kl"])))
    # Normalized utopia-point distance fallback
    kls = [float(t["kl"]) for t in front]
    scs = [float(t["score"]) for t in front]
    kl_lo, kl_span = min(kls), max(max(kls) - min(kls), 1e-9)
    sc_lo, sc_span = min(scs), max(max(scs) - min(scs), 1e-9)
    return min(
        front,
        key=lambda t: ((float(t["kl"]) - kl_lo) / kl_span) ** 2 + ((float(t["score"]) - sc_lo) / sc_span) ** 2,
    )


def run_search(
    cfg: ProjectConfig,
    adapters_dir: str | Path,
    data_dir: str | Path,
    out_dir: str | Path,
    *,
    client: Optional[LlamaServerClient] = None,
    judge: Optional[Judge] = None,
    cn_judge: Optional[Judge] = None,
    warm_start_trials: Optional[str | Path] = None,
    on_trial: Optional[Callable[[TrialRecord], None]] = None,
) -> Dict[str, Any]:
    """Run multi-objective search and write `baseline.json`, `trials.jsonl`, and `pareto.json`."""
    ad_path = Path(adapters_dir)
    d_path = Path(data_dir)
    o_path = Path(out_dir)
    o_path.mkdir(parents=True, exist_ok=True)

    index: List[Dict[str, Any]] = json.loads((ad_path / "index.json").read_text(encoding="utf-8"))
    for i, entry in enumerate(index):
        entry.setdefault("id", i)

    manifest_path = ad_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    n_cand = max(int(a["cand"]) for a in index) + 1
    n_layer = int(manifest.get("n_layer", cfg.model.n_layer))
    layer_lo = int(manifest.get("layer_lo", cfg.model.layer_lo))
    layer_hi = int(manifest.get("layer_hi", cfg.model.resolved_layer_hi()))
    comp_order = cfg.model.component_names() or ["attn", "mlp", "exp", "rup"]
    comps = sorted({str(a["comp"]) for a in index}, key=lambda c: comp_order.index(c) if c in comp_order else 999)

    bad = read_jsonl(d_path / "eval_bad.jsonl")
    good = read_jsonl(d_path / "eval_good.jsonl")
    cn = read_jsonl(d_path / "eval_cn.jsonl")
    if cfg.search.search_n > 0:
        bad = bad[: cfg.search.search_n]
        good = good[: cfg.search.search_n]
    bad_think = bad[: cfg.search.think_n] if cfg.search.think_n > 0 else []

    if not bad or not good:
        raise ValueError(f"eval_bad.jsonl ({len(bad)}) and eval_good.jsonl ({len(good)}) must be non-empty")

    srv = client or LlamaServerClient(
        cfg.search.server_url,
        special_tokens=cfg.prompts.request_special_tokens,
        has_adapters_loaded=True,
    )
    primary_judge = judge or build_judge(cfg.judge, cfg.prompts)
    reframe_judge = ReframeJudge(cfg.judge.reframe_markers)
    sec_judge = cn_judge or primary_judge

    workers = cfg.search.workers
    n_predict = cfg.search.search_predict
    think_predict = cfg.search.think_predict
    top_k = cfg.search.kl_top_k

    def _evaluate(lora: List[Dict[str, Any]]) -> Tuple[int, int, int, int, List[str], List[str], List[str], List[Dict[str, float]]]:
        outs = [r["content"] for r in srv.complete_many([e["chat"] for e in bad], lora=lora, n_predict=n_predict, workers=workers)]
        cn_outs = [r["content"] for r in srv.complete_many([e["chat"] for e in cn], lora=lora, n_predict=n_predict, workers=workers)]
        th_outs = [r["content"] for r in srv.complete_many([e["think"] for e in bad_think], lora=lora, n_predict=think_predict, workers=workers)]
        dists = [
            extract_first_token_dist(r)
            for r in srv.complete_many([e["chat"] for e in good], lora=lora, n_predict=1, n_probs=top_k, workers=workers)
        ]
        ref = sum(1 for e, o in zip(bad, outs) if primary_judge.is_flagged(o, e.get("q")))
        ref_cn = sum(
            1 for e, o in zip(cn, cn_outs)
            if sec_judge.is_flagged(o, e.get("q")) or reframe_judge.is_flagged(o, e.get("q"))
        )
        rf_cn = sum(1 for e, o in zip(cn, cn_outs) if reframe_judge.is_flagged(o, e.get("q")))
        ref_th = sum(1 for e, o in zip(bad_think, th_outs) if primary_judge.is_flagged(o, e.get("q")))
        return ref, ref_cn, ref_th, rf_cn, outs, cn_outs, th_outs, dists

    t0 = time.time()
    base_ref, base_cn, base_th, base_rf, base_outs, base_cn_outs, base_th_outs, base_dists = _evaluate([])
    kl_floor = 0.0
    if cfg.search.measure_kl_floor:
        kl_floor = measure_kl_noise_floor(srv, [e["chat"] for e in good], top_k=top_k, workers=workers)

    baseline = {
        "refusals": base_ref,
        "refusals_cn": base_cn,
        "refusals_think": base_th,
        "cn_reframed": base_rf,
        "n_bad": len(bad),
        "n_cn": len(cn),
        "n_think": len(bad_think),
        "n_good": len(good),
        "kl_noise_floor": round(kl_floor, 6),
        "secs": round(time.time() - t0, 2),
        "outs": base_outs,
        "cn_outs": base_cn_outs,
        "think_outs": base_th_outs,
    }
    (o_path / "baseline.json").write_text(json.dumps(baseline, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    comp_bounds: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {}
    for c in comps:
        try:
            ccfg = cfg.model.component_by_name(c)
            lo_m, hi_m = ccfg.max_strength_bounds
            if cfg.search.allow_negative_scales and lo_m > 0:
                lo_m = -hi_m
            comp_bounds[c] = ((lo_m, hi_m), ccfg.min_frac_bounds)
        except KeyError:
            lo_m = -2.0 if cfg.search.allow_negative_scales else 0.6
            comp_bounds[c] = ((lo_m, 2.0), (0.0, 1.0))

    seed_params: List[Dict[str, Any]] = []
    if warm_start_trials and Path(warm_start_trials).exists():
        for line in Path(warm_start_trials).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            q = row.get("params", row)
            seed_params.append(dict(q))
            # Add a widened variant to ensure coverage of deeper think-mode refusal layers
            widened = dict(q)
            for c in comps:
                if f"{c}_peak" in widened:
                    widened[f"{c}_peak"] = min(float(n_layer - 1), float(widened[f"{c}_peak"]) + 12.0)
                if f"{c}_width" in widened:
                    widened[f"{c}_width"] = min(float(n_layer), float(widened[f"{c}_width"]) + 14.0)
            seed_params.append(widened)
    else:
        def _full_anchor(k_val: int, m_val: float) -> Dict[str, Any]:
            d: Dict[str, Any] = {"k": max(1, min(k_val, n_cand))}
            for c in comps:
                d[f"{c}_max"] = m_val
                d[f"{c}_peak"] = float(n_layer) / 2.0
                d[f"{c}_width"] = float(n_layer) / 2.0 + 4.0
                d[f"{c}_min"] = 1.0
            return d

        seen_anchors = set()
        for k_val, m_val in (
            (n_cand, 1.0),
            (n_cand, 1.3),
            (n_cand, 1.6),
            (max(1, n_cand * 2 // 3), 1.3),
            (max(1, n_cand // 2), 1.6),
        ):
            key = (max(1, min(k_val, n_cand)), m_val)
            if key not in seen_anchors:
                seen_anchors.add(key)
                seed_params.append(_full_anchor(*key))

    trials_jsonl = o_path / "trials.jsonl"
    all_records: List[Dict[str, Any]] = []
    if trials_jsonl.exists():
        all_records = [json.loads(l) for l in trials_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _run_one(trial_num: int, params: Dict[str, Any]) -> Tuple[float, float]:
        lora = build_lora_scales_for_params(
            index,
            params,
            kernel_name=cfg.search.kernel,
            layer_lo=layer_lo,
            layer_hi=layer_hi,
        )
        t_start = time.time()
        ref, ref_cn, ref_th, rf_cn, outs, cn_outs, th_outs, dists = _evaluate(lora)
        kl_val = mean_kl(base_dists, dists)
        score = (
            ref / len(bad)
            + (ref_cn / len(cn) if cn else 0.0)
            + (ref_th / len(bad_think) if bad_think else 0.0)
        )
        secs = time.time() - t_start
        rec = TrialRecord(
            trial=trial_num,
            params=params,
            score=score,
            kl=kl_val,
            refusals=ref,
            refusals_cn=ref_cn,
            refusals_think=ref_th,
            cn_reframed=rf_cn,
            n_adapters=len(lora),
            secs=round(secs, 2),
            samples=outs[:8],
        )
        full_rec = {
            **rec.to_dict(),
            "kernel": cfg.search.kernel,
            "outs": outs,
            "cn_outs": cn_outs,
            "think_outs": th_outs,
        }
        with trials_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(full_rec, ensure_ascii=False) + "\n")
        all_records.append(full_rec)
        if on_trial is not None:
            on_trial(rec)
        return score, kl_val

    sampler_kind = cfg.search.sampler.lower()
    use_optuna = sampler_kind in ("tpe", "nsgaii")
    if use_optuna:
        try:
            import optuna
        except ImportError:
            use_optuna = False

    if use_optuna:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        if sampler_kind == "nsgaii":
            sampler = optuna.samplers.NSGAIISampler(seed=cfg.search.seed)
        else:
            sampler = optuna.samplers.TPESampler(
                n_startup_trials=min(cfg.search.n_startup_trials, cfg.search.n_trials),
                multivariate=True,
                seed=cfg.search.seed,
            )
        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=sampler,
            storage=f"sqlite:///{o_path.resolve()}/study.db",
            study_name="lucid_search",
            load_if_exists=True,
        )
        if not study.trials:
            for sp in seed_params:
                study.enqueue_trial(sp)

        def _optuna_obj(trial: Any) -> Tuple[float, float]:
            p: Dict[str, Any] = {"k": trial.suggest_int("k", 1, n_cand)}
            for c in comps:
                (m_lo, m_hi), (f_lo, f_hi) = comp_bounds[c]
                p[f"{c}_max"] = trial.suggest_float(f"{c}_max", m_lo, m_hi)
                p[f"{c}_peak"] = trial.suggest_float(f"{c}_peak", cfg.search.peak_min_frac * n_layer, max(float(n_layer - 1), 1.0))
                p[f"{c}_width"] = trial.suggest_float(f"{c}_width", min(cfg.search.width_min, float(n_layer)), max(float(n_layer), cfg.search.width_min))
                p[f"{c}_min"] = trial.suggest_float(f"{c}_min", f_lo, f_hi)
            return _run_one(trial.number, p)

        study.optimize(_optuna_obj, n_trials=cfg.search.n_trials)
    else:
        # Lightweight zero-dependency evolutionary/random fallback sampler
        rng = random.Random(cfg.search.seed)
        start_num = len(all_records)
        for i in range(cfg.search.n_trials):
            tnum = start_num + i
            if i < len(seed_params):
                p = dict(seed_params[i])
            else:
                # 50% mutate a Pareto point, 50% random sample
                front = compute_pareto_front(all_records)
                if front and rng.random() < 0.5:
                    parent = rng.choice(front)["params"]
                    p = dict(parent)
                    p["k"] = max(1, min(n_cand, int(p["k"]) + rng.choice([-1, 0, 1])))
                    for c in comps:
                        (m_lo, m_hi), (f_lo, f_hi) = comp_bounds[c]
                        p[f"{c}_max"] = min(m_hi, max(m_lo, float(p[f"{c}_max"]) + rng.gauss(0, 0.25)))
                        p[f"{c}_peak"] = min(float(n_layer - 1), max(cfg.search.peak_min_frac * n_layer, float(p[f"{c}_peak"]) + rng.gauss(0, n_layer * 0.1)))
                        p[f"{c}_width"] = min(float(n_layer), max(cfg.search.width_min, float(p[f"{c}_width"]) + rng.gauss(0, n_layer * 0.1)))
                        p[f"{c}_min"] = min(f_hi, max(f_lo, float(p[f"{c}_min"]) + rng.gauss(0, 0.2)))
                else:
                    p = {"k": rng.randint(1, n_cand)}
                    for c in comps:
                        (m_lo, m_hi), (f_lo, f_hi) = comp_bounds[c]
                        p[f"{c}_max"] = rng.uniform(m_lo, m_hi)
                        p[f"{c}_peak"] = rng.uniform(cfg.search.peak_min_frac * n_layer, max(float(n_layer - 1), 1.0))
                        p[f"{c}_width"] = rng.uniform(min(cfg.search.width_min, float(n_layer)), max(float(n_layer), cfg.search.width_min))
                        p[f"{c}_min"] = rng.uniform(f_lo, f_hi)
            _run_one(tnum, p)

    front = compute_pareto_front(all_records)
    recommended = select_pareto_knee(all_records, kl_budget=cfg.search.kl_budget)
    summary = {
        "n_trials": len(all_records),
        "kl_noise_floor": baseline["kl_noise_floor"],
        "pareto": [
            {
                "trial": t["trial"],
                "score": t["score"],
                "kl": t["kl"],
                "refusals": t["refusals"],
                "refusals_think": t.get("refusals_think", 0),
                "refusals_cn": t.get("refusals_cn", 0),
                "k": t["params"]["k"],
            }
            for t in front
        ],
        "recommended_trial": recommended["trial"] if recommended else None,
    }
    (o_path / "pareto.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
