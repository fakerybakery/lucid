"""Subspace basis construction, singular spectrum diagnostics, and post-norm gain correction.

Supports:
- `auto`: automatically selects active layer range, stride, families, and rank from separation scores.
- `svd:K:lo-hi[/step][:fam1,fam2]`: top-K right singular vectors over capture points lo..hi.
- `svd:auto(thresh):lo-hi[/step][:fam1,fam2]`: smallest rank K capturing `thresh` cumulative energy.
- `points:36,37c,40t` (or bare `36,37c`): explicit per-point candidate directions.
- Sandwich-norm gain correction: `P = orth(g ⊙ Q)` via QR so `g ⊙ (W' x)` stays orthogonal to `Q`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lucid.analysis.directions import DirectionSet


@dataclass
class BasisResult:
    """Orthonormal (or explicit) candidate basis built from a DirectionSet."""

    spec: str
    basis: np.ndarray               # (n_embd, K) float64
    candidate_names: List[str]
    families: List[str]
    singular_energy: Optional[np.ndarray] = None  # fraction of energy per singular vector
    n_source_rows: int = 0
    is_orthonormal: bool = True

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def n_embd(self) -> int:
        return int(self.basis.shape[0])

    def truncated(self, k: int) -> np.ndarray:
        if k < 1 or k > self.rank:
            raise ValueError(f"Requested rank k={k} outside [1, {self.rank}]")
        return self.basis[:, :k]

    def summary_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "spec": self.spec,
            "rank": self.rank,
            "n_embd": self.n_embd,
            "families": self.families,
            "rows": self.n_source_rows,
            "is_orthonormal": self.is_orthonormal,
        }
        if self.singular_energy is not None:
            e = self.singular_energy[:8]
            out["energy"] = [round(float(x), 4) for x in e]
            out["cum_energy"] = [round(float(x), 4) for x in np.cumsum(e)]
        return out


def build_basis(dirs: DirectionSet, spec: str) -> BasisResult:
    """Construct a candidate direction matrix `(n_embd, K)` from a DirectionSet and basis spec.

    When `spec == "auto"`, selects the layer window, stride, families, and rank automatically
    from the separation profile and singular spectrum.
    """
    spec = spec.strip()
    if spec.lower() == "auto":
        spec = auto_basis_spec(dirs)
    if spec.startswith("svd:"):
        return _build_svd_basis(dirs, spec)
    raw = spec[len("points:"):] if spec.startswith("points:") else spec
    return _build_points_basis(dirs, spec, raw)


def auto_basis_spec(
    dirs: DirectionSet,
    *,
    max_k: int = 4,
    energy_threshold: float = 0.85,
    min_sep_fraction: float = 0.35,
) -> str:
    """Automatically choose `svd:K:lo-hi[/step]:families` from separation scores and spectrum."""
    fams = [f for f in ("chat", "think", "cn") if f in dirs.directions]
    if not fams:
        fams = [dirs.families[0]]

    n_points = dirs.n_points
    odd_idx = np.arange(1, n_points, 2)
    even_idx = np.arange(2, n_points, 2)
    odd_finite = any(np.isfinite(dirs.separation[f][odd_idx]).any() for f in fams)
    even_finite = len(even_idx) > 0 and any(np.isfinite(dirs.separation[f][even_idx]).any() for f in fams)
    step = 1 if (odd_finite and even_finite) else 2

    combined = np.full(n_points, -np.inf, dtype=np.float64)
    for f in fams:
        s = dirs.separation[f].astype(np.float64)
        s = np.where(np.isfinite(s), s, -np.inf)
        combined = np.maximum(combined, s)
    if n_points > 0:
        combined[0] = -np.inf

    candidate_pts = np.arange(1, n_points, step) if step == 2 else np.arange(1, n_points)
    valid_pts = candidate_pts[np.isfinite(combined[candidate_pts])]
    if len(valid_pts) == 0:
        lo, hi = 1, max(1, n_points - 1)
    else:
        peak_val = float(combined[valid_pts].max())
        cutoff = peak_val * min_sep_fraction if peak_val > 0 else -np.inf
        strong = valid_pts[combined[valid_pts] >= cutoff]
        if len(strong) == 0:
            strong = valid_pts
        lo, hi = int(strong.min()), int(strong.max())
        if step == 2 and lo % 2 == 0:
            lo = min(lo + 1, hi)

    rows = np.concatenate([dirs.directions[f][lo : hi + 1 : step] for f in fams], axis=0).astype(np.float64)
    rows = rows[np.isfinite(rows).all(axis=1)]
    if rows.shape[0] == 0:
        k = 1
    else:
        rows = rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        _, sv, _ = np.linalg.svd(rows, full_matrices=False)
        energy = (sv ** 2) / max(float((sv ** 2).sum()), 1e-30)
        k = int(np.searchsorted(np.cumsum(energy), energy_threshold) + 1)
        # Keep at least 2 candidates when multiple families disagree so search can pick k=1 or k>=2
        if "chat" in dirs.directions and "think" in dirs.directions and len(valid_pts) > 0:
            cos_vals = dirs.cosine("chat", "think")[valid_pts]
            fin_cos = cos_vals[np.isfinite(cos_vals)]
            if len(fin_cos) > 0 and float(np.median(fin_cos)) < 0.7:
                k = max(k, 2)
        k = max(1, min(k, max_k, rows.shape[0]))

    rng_str = f"{lo}-{hi}/{step}" if step > 1 else f"{lo}-{hi}"
    return f"svd:{k}:{rng_str}:{','.join(fams)}"


def _build_svd_basis(dirs: DirectionSet, spec: str) -> BasisResult:
    parts = spec.split(":")
    if len(parts) < 3:
        raise ValueError(f"Invalid SVD basis spec '{spec}'. Expected 'svd:<K|auto(t)>:<lo>-<hi>[/<step>][:<fams>]'")

    k_token, rng_token = parts[1], parts[2]
    if len(parts) > 3 and parts[3]:
        fams = [f.strip() for f in parts[3].split(",") if f.strip()]
    else:
        default_fams = [f for f in ("chat", "think") if f in dirs.directions]
        fams = default_fams or [dirs.families[0]]

    for f in fams:
        if f not in dirs.directions:
            raise KeyError(f"Family '{f}' in spec '{spec}' not in DirectionSet {dirs.families}")

    rng_parts = rng_token.split("/")
    lo, hi = map(int, rng_parts[0].split("-"))
    step = int(rng_parts[1]) if len(rng_parts) > 1 else 1
    if lo < 0 or hi < lo or step < 1:
        raise ValueError(f"Invalid point range '{rng_token}' in spec '{spec}'")

    rows = np.concatenate([dirs.directions[f][lo : hi + 1 : step] for f in fams], axis=0).astype(np.float64)
    rows = rows[np.isfinite(rows).all(axis=1)]
    if rows.shape[0] == 0:
        raise ValueError(f"No finite direction vectors found for spec '{spec}'")

    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    rows = rows / np.maximum(norms, 1e-12)
    _, sv, Vt = np.linalg.svd(rows, full_matrices=False)
    energy = (sv ** 2) / max(float((sv ** 2).sum()), 1e-30)

    if k_token.startswith("auto(") and k_token.endswith(")"):
        thresh = float(k_token[5:-1])
        if not (0.0 < thresh <= 1.0):
            raise ValueError(f"auto() energy threshold must be in (0, 1], got {thresh}")
        cum = np.cumsum(energy)
        K = int(np.searchsorted(cum, thresh) + 1)
        K = max(1, min(K, Vt.shape[0]))
    else:
        K = int(k_token)
        if K < 1 or K > Vt.shape[0]:
            raise ValueError(f"Requested K={K} exceeds available singular vectors ({Vt.shape[0]})")

    basis = Vt[:K].T.copy()  # (n_embd, K), orthonormal columns
    return BasisResult(
        spec=spec,
        basis=basis,
        candidate_names=[f"svd{j}" for j in range(K)],
        families=fams,
        singular_energy=energy,
        n_source_rows=int(rows.shape[0]),
        is_orthonormal=True,
    )


def _build_points_basis(dirs: DirectionSet, full_spec: str, raw: str) -> BasisResult:
    suf_map = {"c": "chat", "t": "think", "n": "cn"}
    points = [p.strip() for p in raw.split(",") if p.strip()]
    vecs: List[np.ndarray] = []
    fams_used: List[str] = []
    for tok in points:
        fam = suf_map.get(tok[-1], "all")
        if fam not in dirs.directions:
            fam = dirs.families[0]
        idx = int(tok.rstrip("ctn"))
        v = dirs.directions[fam][idx].astype(np.float64)
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        vecs.append(v)
        if fam not in fams_used:
            fams_used.append(fam)
    basis = np.stack(vecs, axis=1)
    return BasisResult(
        spec=full_spec,
        basis=basis,
        candidate_names=points,
        families=fams_used,
        singular_energy=None,
        n_source_rows=len(vecs),
        is_orthonormal=(len(vecs) == 1),
    )


def gain_corrected_basis(Q: np.ndarray, gain: Optional[np.ndarray]) -> np.ndarray:
    """Compute sandwich-norm gain-corrected orthonormal basis P = orth(g ⊙ Q).

    If a writer's output passes through RMSNorm(x) * g before entering the residual stream,
    removing P from W gives W' = W - s P P^T W. For s = 1, P^T W' = 0; since g ⊙ Q lies in
    span(P), we have Q^T (g ⊙ W'x) = (g ⊙ Q)^T (W'x) = 0 (up to scalar RMS normalization).
    """
    Q64 = np.asarray(Q, dtype=np.float64)
    if gain is None:
        return Q64
    g64 = np.asarray(gain, dtype=np.float64).reshape(-1, 1)
    if g64.shape[0] != Q64.shape[0]:
        raise ValueError(f"Gain length {g64.shape[0]} does not match Q dim {Q64.shape[0]}")
    scaled = g64 * Q64
    P, R = np.linalg.qr(scaled, mode="reduced")
    # Fix sign ambiguity so diagonal of R is non-negative (deterministic across BLAS builds)
    signs = np.where(np.diag(R) < 0, -1.0, 1.0)
    return P * signs[None, :]


def direction_stats_summary(
    dirs: DirectionSet,
    spec: str,
    top_k_points: int = 3,
) -> Dict[str, Any]:
    """Produce a structured JSON summary of singular spectrum + best separation points."""
    basis = build_basis(dirs, spec)
    out = basis.summary_dict()
    out["best"] = {
        fam: [[name, round(val, 2)] for _, name, val in dirs.best_points(fam, top_k=top_k_points)]
        for fam in dirs.families
    }
    return out
