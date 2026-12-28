"""Declarative llama.cpp model graph auditor and source patcher.

Checks `src/models/<arch>.cpp` for pre-FFN capture hooks (`ffn_inp` / `hc_ffn_pre`) and
raw `ggml_mul_mat` calls on residual writers that would silently bypass LoRA adapters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class PatchOp:
    file_rel: str
    old: str
    new: str
    description: str = ""
    count: int = 1          # exact number of occurrences of `old` expected in an unpatched file
    optional: bool = False  # skip when `old` is absent (some llama.cpp versions do not need the patch)


@dataclass
class GraphAuditResult:
    arch_file: str
    has_capture_hook: bool
    capture_hooks_found: List[str]
    has_lora_attn_routing: bool
    has_lora_ffn_routing: bool
    raw_wo_mul_mat_lines: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.has_capture_hook and not self.raw_wo_mul_mat_lines


KNOWN_PATCHES: Dict[str, List[PatchOp]] = {
    "qwen4exp": [
        PatchOp(
            "src/models/qwen4exp.cpp",
            "        ggml_tensor * cur = attn_mix.cur;\n",
            '        ggml_tensor * cur = attn_mix.cur;\n        cb(cur, "hc_attn_pre", il);\n',
            "Expose pre-attention hyper-connection stream for capture",
        ),
        PatchOp(
            "src/models/qwen4exp.cpp",
            "        cur = ffn_mix.cur;\n",
            '        cur = ffn_mix.cur;\n        cb(cur, "hc_ffn_pre", il);\n',
            "Expose pre-FFN hyper-connection stream for capture",
        ),
    ],
    "glm5-next": [
        PatchOp(
            "src/models/glm5-next.cpp",
            "cur   = ggml_mul_mat(ctx0, layer.wo, gated);",
            "cur   = build_lora_mm(layer.wo, gated);",
            "Route KDA attention output through build_lora_mm so LoRA adapters apply",
        ),
        PatchOp(
            "src/models/glm5-next.cpp",
            "out = ggml_mul_mat(ctx0, layer.wo, out);",
            "out = build_lora_mm(layer.wo, out);",
            "Route DSA attention output through build_lora_mm so LoRA adapters apply",
        ),
    ],
    "bailingmoe3": [
        PatchOp(
            "src/models/bailingmoe3.cpp",
            "        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);\n"
            "        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
            "        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);\n"
            '        cb(ffn_inp, "ffn_inp", il);\n'
            "        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);",
            "Expose ffn_inp capture hook on bailingmoe3",
        ),
        # Mainline calls ggml_mul_mat directly on layer.wo, which silently ignores attention adapters.
        # The Xylolabs fork already uses build_lora_mm, so both ops are optional.
        PatchOp(
            "src/models/bailingmoe3.cpp",
            "cur = ggml_mul_mat(ctx0, layer.wo, ggml_cont_2d(ctx0, out, d_inner, n_tokens));",
            "cur = build_lora_mm(layer.wo, ggml_cont_2d(ctx0, out, d_inner, n_tokens));",
            "Route KDA attention output through build_lora_mm so LoRA adapters apply",
            optional=True,
        ),
        PatchOp(
            "src/models/bailingmoe3.cpp",
            "cur = ggml_mul_mat(ctx0, layer.wo, ggml_cont_2d(ctx0, cur, v_head_dim * n_head, n_tokens));",
            "cur = build_lora_mm(layer.wo, ggml_cont_2d(ctx0, cur, v_head_dim * n_head, n_tokens));",
            "Route MLA attention output (main graph + MTP block) through build_lora_mm so LoRA adapters apply",
            count=2,
            optional=True,
        ),
    ],
    "hy_v4_flash": [
        PatchOp(
            "src/models/hy-v4-flash.cpp",
            "        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);\n",
            '        cb(ffn_hc.cur, "ffn_inp", il);\n'
            "        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);\n",
            "Expose collapsed hyper-connection FFN input stream as ffn_inp",
        ),
    ],
}


KNOWN_PATCHES["qwen38-flash-next"] = KNOWN_PATCHES["qwen4exp"]
KNOWN_PATCHES["qwen4-moe"] = KNOWN_PATCHES["qwen4exp"]
KNOWN_PATCHES["qwen4_moe"] = KNOWN_PATCHES["qwen4exp"]
KNOWN_PATCHES["qwen4"] = KNOWN_PATCHES["qwen4exp"]

KNOWN_PATCHES["hy_v4"] = [
    PatchOp(
        "src/models/hy-v4.cpp",
        '        cur = ffn_hc.cur;\n        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);\n',
        '        cur = ffn_hc.cur;\n        cb(cur, "ffn_inp", il);\n        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);\n',
        "Expose the FFN input stream as ffn_inp",
    ),
]
KNOWN_PATCHES["kimi-k3"] = [
    PatchOp(
        "src/models/kimi-k3.cpp",
        '        cur = use_attn_res ? res_mix(prefix_sum, layer.ffn_res_score, n_tokens, il)\n                           : prefix_sum;\n',
        '        cur = use_attn_res ? res_mix(prefix_sum, layer.ffn_res_score, n_tokens, il)\n                           : prefix_sum;\n        cb(cur, "ffn_inp", il);\n',
        "Expose the FFN input stream as ffn_inp",
    ),
]
KNOWN_PATCHES["kimi-k31"] = [
    PatchOp(
        "src/models/kimi-k31.cpp",
        '        cur = use_attn_res ? res_mix(prefix_sum, layer.ffn_res_score, n_tokens, il)\n                           : prefix_sum;\n',
        '        cur = use_attn_res ? res_mix(prefix_sum, layer.ffn_res_score, n_tokens, il)\n                           : prefix_sum;\n        cb(cur, "ffn_inp", il);\n',
        "Expose the FFN input stream as ffn_inp",
    ),
]
KNOWN_PATCHES["lfm3"] = [
    PatchOp(
        "src/models/lfm3.cpp",
        '        cur = ggml_add(ctx0, cur, prev_cur);\n',
        '        cur = ggml_add(ctx0, cur, prev_cur);\n        cb(cur, "ffn_inp", il);\n',
        "Expose the FFN input stream as ffn_inp",
    ),
]
KNOWN_PATCHES["raon1"] = [
    PatchOp(
        "src/models/raon1-mini.cpp",
        '        cur = build_hc_pre(inp, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);\n',
        '        cur = build_hc_pre(inp, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);\n        cb(cur, "ffn_inp", il);\n',
        "Expose the FFN input stream as ffn_inp",
    ),
]
KNOWN_PATCHES["nemochonk"] = [
    PatchOp(
        "src/models/nemochonk.cpp",
        '        auto * sum = build_lora_mm(weights, streams);\n        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);\n',
        '        auto * sum = build_lora_mm(weights, streams);\n        auto * pre = ggml_reshape_2d(ctx0, sum, n_embd, n_tokens);\n        if (il >= 0) {\n            // blocks without an FFN expose their attention input as ffn_inp so every block has the point\n            const auto & lr = model.layers[il];\n            if (weights == (lr.hc_ffn_read ? lr.hc_ffn_read : lr.hc_attn_read)) {\n                cb(pre, "ffn_inp", il);\n            } else if (weights == lr.hc_attn_read) {\n                cb(pre, "hc_attn_pre", il);\n            }\n        }\n        return build_norm(pre, norm, nullptr, LLM_NORM_RMS, il);\n',
        "Expose the pre-norm attention and FFN reads as hc_attn_pre / ffn_inp",
    ),
]

for _alias, _key in {
    "hy-v4": "hy_v4", "hy_v4_vl": "hy_v4", "kimi_k3": "kimi-k3", "kimi_k31": "kimi-k31",
    "raon1_mini": "raon1", "raon1-mini": "raon1", "mistral_large5": "nemochonk",
}.items():
    KNOWN_PATCHES[_alias] = KNOWN_PATCHES[_key]


def audit_llama_cpp_arch(arch_cpp_path: str | Path) -> GraphAuditResult:
    """Static audit of a llama.cpp `src/models/<arch>.cpp` file for capture hooks and LoRA routing."""
    p = Path(arch_cpp_path)
    src = p.read_text(encoding="utf-8")

    hook_names = re.findall(
        r'cb\s*\([^,]+,\s*"(ffn_inp|hc_ffn_pre|attn_residual|hc_attn_pre|l_out)"',
        src,
    )
    has_ffn_hook = any(h in ("ffn_inp", "hc_ffn_pre", "attn_residual") for h in hook_names)

    has_lora_attn = bool(
        re.search(r"\b(build_attn|build_lora_mm\s*\(\s*(?:layer|l|model\.layers\[il\])\.(?:wo|ssm_out))", src)
    )
    has_lora_ffn = bool(
        re.search(r"\b(build_ffn|build_moe_ffn|build_lora_mm\s*\(\s*(?:layer|l|model\.layers\[il\])\.ffn_)", src)
    )

    raw_wo_lines = [
        line.strip()
        for line in src.splitlines()
        if re.search(r"ggml_mul_mat\s*\([^,]+,\s*(?:layer|l|model\.layers\[il\])\.(?:wo|ssm_out|ffn_down|ffn_routed_up|ffn_latent_up)\b", line)
    ]

    warnings: List[str] = []
    if not has_ffn_hook:
        warnings.append(
            f"No pre-FFN capture hook (ffn_inp / hc_ffn_pre / attn_residual) found in {p.name}. "
            "Add cb(ffn_inp, \"ffn_inp\", il) or pass --capture-odd-prefix to llama-ablate-capture."
        )
    if raw_wo_lines:
        warnings.append(
            f"Found {len(raw_wo_lines)} raw ggml_mul_mat call(s) on residual writer weights in {p.name}: "
            "LoRA adapters will be silently ignored unless routed through build_lora_mm()."
        )
    if not has_lora_attn:
        warnings.append(f"Could not confirm attention output LoRA routing in {p.name}.")
    if not has_lora_ffn:
        warnings.append(f"Could not confirm FFN/MoE LoRA routing in {p.name}.")

    return GraphAuditResult(
        arch_file=str(p),
        has_capture_hook=has_ffn_hook,
        capture_hooks_found=sorted(set(hook_names)),
        has_lora_attn_routing=has_lora_attn,
        has_lora_ffn_routing=has_lora_ffn,
        raw_wo_mul_mat_lines=raw_wo_lines,
        warnings=warnings,
    )


def apply_llama_cpp_patches(
    llama_cpp_root: str | Path,
    arch: str,
    *,
    extra_patches: Optional[List[PatchOp]] = None,
    dry_run: bool = False,
) -> List[str]:
    """Apply declarative source patches for `arch` idempotently to a llama.cpp checkout."""
    root = Path(llama_cpp_root)
    ops = list(KNOWN_PATCHES.get(arch, [])) + list(extra_patches or [])
    applied: List[str] = []

    for op in ops:
        target = root / op.file_rel
        if not target.exists():
            raise FileNotFoundError(f"Expected llama.cpp file not found: {target}")
        src = target.read_text(encoding="utf-8")
        if op.new in src:
            applied.append(f"already applied: {op.file_rel} ({op.description})")
            continue
        count = src.count(op.old)
        if count == 0 and op.optional:
            applied.append(f"not needed: {op.file_rel} ({op.description})")
            continue
        if count != op.count:
            raise RuntimeError(
                f"Patch mismatch in {op.file_rel} ({op.description}): expected {op.count} match(es), found {count}"
            )
        if not dry_run:
            target.write_text(src.replace(op.old, op.new), encoding="utf-8")
        applied.append(f"{'would patch' if dry_run else 'patched'}: {op.file_rel} ({op.description})")
    return applied
