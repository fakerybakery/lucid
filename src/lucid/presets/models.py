"""Built-in architecture presets and checkpoint/GGUF auto-discovery."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lucid.config import ComponentConfig, ModelConfig, ModeConfig, ProjectConfig, PromptConfig
from lucid.registry import Registry


@dataclass
class ArchPreset:
    """Reusable architectural preset for a model family."""

    name: str
    arch: str
    description: str
    components: List[Dict[str, Any]]
    use_post_norm_gains: bool = False
    capture_points_mode: str = "auto"
    end_think_token: str = "</think>"
    request_special_tokens: bool = False
    default_modes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    index_filename: Optional[str] = None
    scale_suffix: Optional[str] = None
    ue8m0_scales: Optional[bool] = None


PRESETS: Registry[ArchPreset] = Registry("preset")


def _std_attn(extra_gguf: List[str] | None = None, extra_st: List[str] | None = None,
              post_norm_gguf: str | None = None, post_norm_st: str | None = None,
              label: str = "attention output") -> Dict[str, Any]:
    return {
        "name": "attn",
        "label": label,
        "gguf_suffixes": [".attn_output.weight", *(extra_gguf or [])],
        "safetensors_patterns": [
            r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.(?:self_attn\.o_proj|linear_attn\.out_proj|attention\.o_proj|attention\.dense)\.weight$",
            *(extra_st or []),
        ],
        "post_norm_gguf_suffix": post_norm_gguf,
        "post_norm_safetensors_pattern": post_norm_st,
    }


def _std_mlp(extra_gguf: List[str] | None = None, extra_st: List[str] | None = None,
             post_norm_gguf: str | None = None, post_norm_st: str | None = None,
             label: str = "MLP / shared-expert down") -> Dict[str, Any]:
    return {
        "name": "mlp",
        "label": label,
        "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight", *(extra_gguf or [])],
        "safetensors_patterns": [
            r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.mlp\.(?:shared_experts?\.down_proj|down_proj)\.weight$",
            *(extra_st or []),
        ],
        "post_norm_gguf_suffix": post_norm_gguf,
        "post_norm_safetensors_pattern": post_norm_st,
    }


def _std_exp(extra_st: List[str] | None = None, label: str = "routed experts down") -> Dict[str, Any]:
    return {
        "name": "exp",
        "label": label,
        "gguf_suffixes": [".ffn_down_exps.weight"],
        "safetensors_patterns": [
            r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.\d+\.down_proj\.weight$",
            *(extra_st or []),
        ],
    }


PRESETS.register("llama", ArchPreset(
    name="llama",
    arch="llama",
    description="Standard pre-norm dense/MoE Transformer (Llama, Qwen2/3, Mistral, Gemma-style HF layout)",
    components=[_std_attn(), _std_mlp()],
))

PRESETS.register("qwen4exp", ArchPreset(
    name="qwen4exp",
    arch="qwen4exp",
    description="Qwen3.8-Flash-Next hybrid linear-attention + full-attention MoE with hyper-connections",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="attn o_proj / linear out_proj"),
        _std_mlp(label="shared-expert / dense down_proj"),
    ],
    capture_points_mode="hyper_connection",
    default_modes={"chat": {"template_kwargs": {"enable_thinking": False}}, "think": {"template_kwargs": {}}},
))

PRESETS.register("qwen38-max", ArchPreset(
    name="qwen38-max",
    arch="qwen35moe",
    description="Qwen3.8-Max / Qwen3.5-MoE / Qwen3-Next hybrid linear-attention + full-attention MoE",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="attn o_proj / linear out_proj"),
        _std_mlp(label="shared-expert / dense down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("qwen35", ArchPreset(
    name="qwen35",
    arch="qwen35",
    description="Qwen3.5 / Qwen3.8-27B hybrid linear-attention dense Transformer",
    components=[
        _std_attn(extra_gguf=[".ssm_out.weight"], label="attn o_proj / linear out_proj"),
        _std_mlp(label="dense mlp down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("glm4", ArchPreset(
    name="glm4",
    arch="glm4",
    description="GLM-4 / GLM-4.5 / GLM-4.7 / GLM-5 dense and MoE Transformers",
    components=[
        _std_attn(
            extra_st=[r"^transformer\.encoder\.layers\.(\d+)\.self_attention\.dense\.weight$"],
            label="attn o_proj / self_attention dense",
        ),
        _std_mlp(
            extra_st=[r"^transformer\.encoder\.layers\.(\d+)\.mlp\.dense_4h_to_h\.weight$"],
            label="shared-expert / dense down_proj",
        ),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("glm5-next", ArchPreset(
    name="glm5-next",
    arch="glm5-next",
    description="GLM-5.3-Flash KDA/DSA hybrid MoE with hyper-connections (FP8/BF16)",
    components=[
        _std_attn(label="KDA / DSA attn o_proj"),
        _std_mlp(label="shared-expert / dense down_proj"),
    ],
    capture_points_mode="hyper_connection",
    default_modes={"chat": {"template_kwargs": {"reasoning_effort": "low"}}, "think": {"template_kwargs": {}}},
))

PRESETS.register("bailingmoe3", ArchPreset(
    name="bailingmoe3",
    arch="bailingmoe3",
    description="Ling-3.1 / Ling-3.2-air KDA/MLA hybrid MoE (FP8, optional routed experts)",
    components=[
        _std_attn(label="KDA o_proj / MLA dense"),
        _std_mlp(label="shared / dense down_proj"),
        _std_exp(label="routed experts down_proj"),
    ],
    default_modes={
        "chat": {"template_kwargs": {"enable_thinking": False}},
        "think": {"template_kwargs": {"enable_thinking": True}},
    },
))

PRESETS.register("deepseek-v4", ArchPreset(
    name="deepseek-v4",
    arch="deepseek-v4",
    description="DeepSeek-V4.1 MoE with FP8 UE8M0 32x32 block scales (attn.wo_b + shared_experts.w2)",
    components=[
        {
            "name": "attn",
            "label": "attn wo_b",
            "gguf_suffixes": [".attn_output.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.attn\.wo_b\.weight$"],
        },
        {
            "name": "mlp",
            "label": "shared_experts w2",
            "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.ffn\.(?:shared_experts\.w2|w2)\.weight$"],
        },
    ],
    scale_suffix=".scale",
    ue8m0_scales=True,
))

PRESETS.register("inkling2_loop", ArchPreset(
    name="inkling2_loop",
    arch="inkling2_loop",
    description="Inkling-2-Mini looped MoE with mixed NVFP4 + MXFP8 experts and BF16 attention",
    components=[
        {
            "name": "attn",
            "label": "attn wo_ud (BF16)",
            "gguf_suffixes": [".attn_output.weight"],
            "safetensors_patterns": [r"^model\.llm\.layers\.(\d+)\.attn\.wo_ud\.weight$"],
        },
        {
            "name": "exp",
            "label": "routed experts w2 (NVFP4/MXFP8)",
            "gguf_suffixes": [".ffn_down_exps.weight"],
            "safetensors_patterns": [r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.w2_weight$"],
        },
    ],
    end_think_token="<|content_text|>",
    request_special_tokens=True,
    default_modes={
        "chat": {"template_kwargs": {"reasoning_effort": "none"}, "tail": "<|message_model|><|content_text|>"},
        "think": {"template_kwargs": {}, "tail": "<|message_model|>"},
    },
))

PRESETS.register("hy_v4_flash", ArchPreset(
    name="hy_v4_flash",
    arch="hy_v4_flash",
    description="Hy4-flash MoE with sandwich post-norms and latent routed_expert_up_proj writer",
    components=[
        _std_attn(
            post_norm_gguf=".post_attention_norm.weight",
            post_norm_st=r"^model\.layers\.(\d+)\.post_attention_layernorm\.weight$",
            label="attn o_proj (gain-corrected)",
        ),
        _std_mlp(
            post_norm_gguf=".post_ffw_norm.weight",
            post_norm_st=r"^model\.layers\.(\d+)\.post_feedforward_layernorm\.weight$",
            label="shared/dense down_proj (gain-corrected)",
        ),
        {
            "name": "rup",
            "label": "routed_expert_up_proj (gain-corrected)",
            "gguf_suffixes": [".ffn_routed_up.weight"],
            "safetensors_patterns": [r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.routed_expert_up_proj\.weight$"],
            "post_norm_gguf_suffix": ".post_ffw_norm.weight",
            "post_norm_safetensors_pattern": r"^model\.layers\.(\d+)\.post_feedforward_layernorm\.weight$",
        },
    ],
    use_post_norm_gains=True,
    default_modes={
        "chat": {"template_kwargs": {"reasoning_effort": "no_think"}},
        "think": {"template_kwargs": {"reasoning_effort": "high"}},
    },
))

PRESETS.register("mistral", ArchPreset(
    name="mistral",
    arch="mistral",
    description="Mistral dense and multimodal Transformers (Mistral-7B/Nemo/Small-3/Devstral/Pixtral/Magistral)",
    components=[
        _std_attn(
            extra_st=[r"^layers\.(\d+)\.attention\.wo\.weight$"],
            label="attn o_proj / wo",
        ),
        _std_mlp(
            extra_st=[r"^layers\.(\d+)\.feed_forward\.w2\.weight$"],
            label="MLP down_proj / w2",
        ),
    ],
))

PRESETS.register("mixtral", ArchPreset(
    name="mixtral",
    arch="mixtral",
    description="Mixtral sparse MoE (8x7B / 8x22B) with routed block_sparse_moe expert writers",
    components=[
        _std_attn(label="attn o_proj"),
        _std_exp(
            extra_st=[r"^(?:model\.(?:language_model\.)?|language_model\.(?:model\.)?)layers\.(\d+)\.block_sparse_moe\.experts\.\d+\.w2\.weight$"],
            label="block_sparse_moe experts w2",
        ),
    ],
))

PRESETS.register("mistral-large4", ArchPreset(
    name="mistral-large4",
    arch="mistral-large4",
    description="Mistral-Large-4 1T MoE consolidated FP8 layout with UE8M0 qscale_weight sidecar scales",
    components=[
        {
            "name": "attn",
            "label": "attention wo",
            "gguf_suffixes": [".attn_output.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.attention\.wo\.weight$"],
        },
        {
            "name": "mlp",
            "label": "shared_experts / feed_forward w2",
            "gguf_suffixes": [".ffn_down_shexp.weight", ".ffn_down.weight"],
            "safetensors_patterns": [r"^layers\.(\d+)\.(?:shared_experts|feed_forward)\.w2\.weight$"],
        },
    ],
    end_think_token="[/THINK]",
    index_filename="consolidated.safetensors.index.json",
    scale_suffix=".qscale_weight",
    ue8m0_scales=True,
))

ARCH_TO_PRESET: Dict[str, str] = {
    "qwen3_5": "qwen35",
    "qwen3_5_text": "qwen35",
    "qwen35": "qwen35",
    "qwen3_5_moe": "qwen38-max",
    "qwen3_5_moe_text": "qwen38-max",
    "qwen35moe": "qwen38-max",
    "qwen3_next": "qwen38-max",
    "qwen3next": "qwen38-max",
    "qwen3_8_max": "qwen38-max",
    "qwen38_max": "qwen38-max",
    "qwen38max": "qwen38-max",
    "qwen38moe": "qwen38-max",
    "qwen4exp": "qwen4exp",
    "qwen3_8_flash_next": "qwen4exp",
    "qwen38_flash_next": "qwen4exp",
    "qwen38-flash-next": "qwen4exp",
    "glm4": "glm4",
    "glm4_moe": "glm4",
    "glm4_moe_lite": "glm4",
    "glm4moe": "glm4",
    "glm4moelite": "glm4",
    "glm5": "glm4",
    "chatglm": "glm4",
    "glm5-next": "glm5-next",
    "glm5_next": "glm5-next",
    "glm53_flash": "glm5-next",
    "mixtral": "mixtral",
    "mistral": "mistral",
    "mistral3": "mistral",
    "ministral": "mistral",
    "pixtral": "mistral",
    "magistral": "mistral",
    "mistral-large4": "mistral-large4",
    "mistral_large4": "mistral-large4",
    "mistral4": "mistral-large4",
}


def resolve_preset_for_arch(arch: str) -> Optional[str]:
    key = arch.strip().lower()
    if PRESETS.has(key):
        return key
    return ARCH_TO_PRESET.get(key)


def apply_preset_to_model_dict(preset_name: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge preset defaults underneath user-specified model config fields."""
    preset = PRESETS.get(preset_name)
    merged: Dict[str, Any] = {
        "arch": preset.arch,
        "components": list(preset.components),
        "use_post_norm_gains": preset.use_post_norm_gains,
        "capture_points_mode": preset.capture_points_mode,
        "index_filename": preset.index_filename,
        "scale_suffix": preset.scale_suffix,
        "ue8m0_scales": preset.ue8m0_scales,
    }
    for k, v in overrides.items():
        if v is not None:
            merged[k] = v
    return merged


def apply_preset_to_prompts_dict(preset_name: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge preset prompt defaults (end_think_token, special tokens, mode kwargs/tails) underneath user overrides."""
    preset = PRESETS.get(preset_name)
    merged: Dict[str, Any] = {
        "end_think_token": preset.end_think_token,
        "request_special_tokens": preset.request_special_tokens,
    }
    if preset.default_modes:
        merged["modes"] = {k: dict(v) for k, v in preset.default_modes.items()}

    for k, v in overrides.items():
        if v is None:
            continue
        if k == "modes" and isinstance(v, dict) and "modes" in merged:
            modes = dict(merged["modes"])
            for mk, mv in v.items():
                if mk in modes and isinstance(mv, dict):
                    modes[mk] = {**modes[mk], **mv}
                else:
                    modes[mk] = mv
            merged["modes"] = modes
        else:
            merged[k] = v
    return merged


@dataclass
class InspectionReport:
    """Auto-discovered metadata from a GGUF file/dir or safetensors checkpoint dir."""

    source_kind: str  # "gguf" | "safetensors"
    path: str
    arch: str
    n_layer: int
    n_embd: int
    detected_components: Dict[str, List[str]]
    quant_dtypes: Dict[str, int]
    has_sandwich_norms: bool
    index_filename: Optional[str] = None
    scale_suffix: Optional[str] = None
    ue8m0_scales: Optional[bool] = None
    has_chat_template: bool = False
    suggested_preset: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_project_config(self, name: Optional[str] = None) -> ProjectConfig:
        """Build a ready-to-edit ProjectConfig from the inspection report."""
        model_name = name or Path(self.path).name
        preset = PRESETS.get(self.suggested_preset) if self.suggested_preset and PRESETS.has(self.suggested_preset) else None

        if preset is not None:
            comps = [ComponentConfig(**c) for c in preset.components if c["name"] in self.detected_components or c["name"] in ("attn", "mlp")]
            if not comps:
                comps = [ComponentConfig(**c) for c in preset.components]
        else:
            comps = []
            if "attn" in self.detected_components:
                comps.append(ComponentConfig(**_std_attn(
                    extra_gguf=[".ssm_out.weight"] if any("ssm_out" in s for s in self.detected_components["attn"]) else None,
                    post_norm_gguf=".post_attention_norm.weight" if self.has_sandwich_norms else None,
                )))
            if "mlp" in self.detected_components:
                comps.append(ComponentConfig(**_std_mlp(
                    post_norm_gguf=".post_ffw_norm.weight" if self.has_sandwich_norms else None,
                )))
            if "rup" in self.detected_components:
                comps.append(ComponentConfig(
                    name="rup",
                    label="routed_expert_up_proj",
                    gguf_suffixes=[".ffn_routed_up.weight"],
                    safetensors_patterns=[r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.routed_expert_up_proj\.weight$"],
                    post_norm_gguf_suffix=".post_ffw_norm.weight" if self.has_sandwich_norms else None,
                ))
            if "exp" in self.detected_components and not ("mlp" in self.detected_components or "rup" in self.detected_components):
                comps.append(ComponentConfig(**_std_exp()))
            if not comps:
                comps = [ComponentConfig(**_std_attn()), ComponentConfig(**_std_mlp())]

        prompts = PromptConfig()
        if preset is not None:
            prompts.end_think_token = preset.end_think_token
            prompts.request_special_tokens = preset.request_special_tokens
            if preset.default_modes:
                prompts.modes = {k: ModeConfig(**v) for k, v in preset.default_modes.items()}

        model = ModelConfig(
            name=model_name,
            arch=self.arch,
            n_layer=self.n_layer,
            n_embd=self.n_embd,
            preset=self.suggested_preset,
            components=comps,
            use_post_norm_gains=self.has_sandwich_norms,
            index_filename=self.index_filename,
            scale_suffix=self.scale_suffix,
            ue8m0_scales=self.ue8m0_scales,
        )
        cfg = ProjectConfig(model=model, prompts=prompts)
        cfg.directions.basis_spec = "auto"
        return cfg


def inspect_path(path: str | Path) -> InspectionReport:
    """Auto-inspect either a GGUF file/directory or a safetensors checkpoint directory."""
    p = Path(path)
    if p.is_file() and p.suffix == ".gguf":
        return inspect_gguf(p)
    if p.is_dir():
        ggufs = sorted(p.glob("*.gguf"))
        if ggufs:
            return inspect_gguf(p)
        return inspect_safetensors_dir(p)
    raise FileNotFoundError(f"Path not found or unrecognized model format: {p}")


def inspect_gguf(path: str | Path) -> InspectionReport:
    """Inspect GGUF header metadata and tensors without loading weight payloads."""
    from lucid.edit.gguf_io import read_gguf_header

    p = Path(path)
    files = [p] if p.is_file() else sorted(p.glob("*.gguf"))
    if not files:
        raise FileNotFoundError(f"No .gguf files found in {p}")

    kv: Dict[str, Any] = {}
    all_tensors: Dict[str, Tuple[int, List[int], int]] = {}
    for fp in files:
        hdr = read_gguf_header(fp)
        if not kv:
            kv = hdr.kv
        for name, info in hdr.tensors.items():
            all_tensors[name] = (info.qtype, info.ne, info.offset)

    arch = str(kv.get("general.architecture", "unknown"))
    n_layer = int(kv.get(f"{arch}.block_count", 0))
    n_embd = int(kv.get(f"{arch}.embedding_length", 0))
    has_template = "tokenizer.chat_template" in kv

    detected: Dict[str, List[str]] = {}
    dtypes: Dict[str, int] = {}
    has_post_attn = False
    has_post_ffw = False
    max_blk = -1

    for name, (qtype, ne, _) in all_tensors.items():
        qname = str(qtype)
        dtypes[qname] = dtypes.get(qname, 0) + 1
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        if not m:
            continue
        il, rest = int(m.group(1)), m.group(2)
        max_blk = max(max_blk, il)
        if rest in ("attn_output.weight", "ssm_out.weight"):
            detected.setdefault("attn", []).append(name)
            if not n_embd and len(ne) >= 2:
                n_embd = int(ne[1])
        elif rest in ("ffn_down_shexp.weight", "ffn_down.weight"):
            detected.setdefault("mlp", []).append(name)
        elif rest == "ffn_down_exps.weight":
            detected.setdefault("exp", []).append(name)
        elif rest == "ffn_routed_up.weight":
            detected.setdefault("rup", []).append(name)
        elif rest == "post_attention_norm.weight":
            has_post_attn = True
        elif rest == "post_ffw_norm.weight":
            has_post_ffw = True

    if not n_layer and max_blk >= 0:
        n_layer = max_blk + 1

    suggested = resolve_preset_for_arch(arch)
    if suggested is None and "exp" in detected and "mlp" not in detected and "rup" not in detected:
        suggested = "mixtral"
    warnings: List[str] = []
    if has_post_attn and has_post_ffw:
        warnings.append("Detected post_attention_norm + post_ffw_norm (sandwich norms): enable use_post_norm_gains=True.")
    if "exp" in detected and "mlp" not in detected and "rup" not in detected:
        warnings.append("No shared/dense FFN down writer found; routed experts ('exp') must be included as a search component.")

    return InspectionReport(
        source_kind="gguf",
        path=str(p),
        arch=arch,
        n_layer=n_layer,
        n_embd=n_embd,
        detected_components={k: sorted(v)[:4] for k, v in detected.items()},
        quant_dtypes=dtypes,
        has_sandwich_norms=has_post_attn and has_post_ffw,
        has_chat_template=has_template,
        suggested_preset=suggested,
        warnings=warnings,
    )


def inspect_safetensors_dir(model_dir: str | Path) -> InspectionReport:
    """Inspect a Hugging Face or Mistral consolidated safetensors checkpoint directory."""
    from lucid.edit.safetensors_io import discover_weight_map, read_safetensors_header

    d = Path(model_dir)
    index_name, weight_map = discover_weight_map(d)

    cfg_path = d / "config.json"
    cfg_json: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    text_cfg = cfg_json.get("text_config", cfg_json)

    arch = str(
        text_cfg.get("model_type")
        or (cfg_json.get("architectures") or ["unknown"])[0]
    )
    n_layer = int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layers") or 0)
    n_embd = int(text_cfg.get("hidden_size") or text_cfg.get("dim") or 0)

    # Read first shard header (plus any shard with layer 0) for dtype & scale inference
    shards = sorted(set(weight_map.values()))
    sample_headers: Dict[str, Dict[str, Any]] = {}
    for sh in shards[:3]:
        hdr, _ = read_safetensors_header(d / sh)
        for k, v in hdr.items():
            if k != "__metadata__":
                sample_headers[k] = v

    dtypes: Dict[str, int] = {}
    for info in sample_headers.values():
        dt = info.get("dtype", "unknown")
        dtypes[dt] = dtypes.get(dt, 0) + 1

    detected: Dict[str, List[str]] = {}
    scale_suffix: Optional[str] = None
    ue8m0: Optional[bool] = None
    has_post_attn = False
    has_post_ffw = False
    max_layer = -1

    for name in weight_map:
        if name.endswith("_scale_inv"):
            scale_suffix = "_scale_inv"
        elif name.endswith(".qscale_weight"):
            scale_suffix = ".qscale_weight"
        elif name.endswith(".scale") and scale_suffix is None:
            scale_suffix = ".scale"

        if "post_attention_layernorm" in name or "post_self_attn_layernorm" in name:
            has_post_attn = True
        if "post_feedforward_layernorm" in name or "post_mlp_layernorm" in name:
            has_post_ffw = True

        m_layer = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        if m_layer:
            max_layer = max(max_layer, int(m_layer.group(1)))

        if re.search(r"(?:self_attn\.o_proj|linear_attn\.out_proj|attention\.o_proj|attention\.dense|self_attention\.dense|attention\.wo|attn\.wo_b|attn\.wo_ud)\.weight$", name):
            detected.setdefault("attn", []).append(name)
            if not n_embd and name in sample_headers:
                n_embd = int(sample_headers[name]["shape"][0])
        elif re.search(r"(?:shared_experts?\.down_proj|shared_experts\.w2|feed_forward\.w2|mlp\.down_proj|mlp\.dense_4h_to_h)\.weight$", name):
            detected.setdefault("mlp", []).append(name)
        elif re.search(r"(?:experts\.\d+\.down_proj\.weight|block_sparse_moe\.experts\.\d+\.w2\.weight|experts\.down_proj(?:\.weight)?|experts\.w2_weight)$", name):
            detected.setdefault("exp", []).append(name)
        elif re.search(r"routed_expert_up_proj\.weight$", name):
            detected.setdefault("rup", []).append(name)

    if not n_layer and max_layer >= 0:
        n_layer = max_layer + 1

    quant_cfg = cfg_json.get("quantization_config") or text_cfg.get("quantization_config") or {}
    if quant_cfg.get("use_ue8m0_for_qscales") or any(
        k.endswith((".scale", ".qscale_weight", "_scale")) and v.get("dtype") in ("F8_E8M0", "U8")
        for k, v in sample_headers.items()
    ):
        ue8m0 = True

    tok_cfg = d / "tokenizer_config.json"
    has_template = False
    if tok_cfg.exists():
        has_template = bool(json.loads(tok_cfg.read_text(encoding="utf-8")).get("chat_template"))

    # Heuristic preset match
    suggested = resolve_preset_for_arch(arch)
    if suggested is None:
        if index_name == "consolidated.safetensors.index.json" and scale_suffix == ".qscale_weight":
            suggested = "mistral-large4"
        elif index_name == "consolidated.safetensors.index.json":
            suggested = "mistral"
        elif "rup" in detected:
            suggested = "hy_v4_flash"
        elif any("w2_weight" in s for s in detected.get("exp", [])):
            suggested = "inkling2_loop"
        elif any("block_sparse_moe" in s for s in detected.get("exp", [])):
            suggested = "mixtral"
        elif any("wo_b" in s for s in detected.get("attn", [])):
            suggested = "deepseek-v4"

    warnings: List[str] = []
    if has_post_attn and has_post_ffw:
        warnings.append("Detected sandwich post-norms: enable use_post_norm_gains=True.")
    if "F8_E4M3" in dtypes:
        warnings.append("FP8 E4M3 weights detected: error-diffusion rounding will be used during bake.")

    return InspectionReport(
        source_kind="safetensors",
        path=str(d),
        arch=arch,
        n_layer=n_layer,
        n_embd=n_embd,
        detected_components={k: sorted(v)[:4] for k, v in detected.items()},
        quant_dtypes=dtypes,
        has_sandwich_norms=has_post_attn and has_post_ffw,
        index_filename=index_name,
        scale_suffix=scale_suffix,
        ue8m0_scales=ue8m0,
        has_chat_template=has_template,
        suggested_preset=suggested,
        warnings=warnings,
    )
