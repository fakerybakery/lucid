"""Zero-config automation: auto-detects backend, chat template, basis spec, and runs end-to-end."""

from __future__ import annotations

import json
import os
import re
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set
import urllib.parse

from lucid.analysis.basis import auto_basis_spec
from lucid.analysis.directions import DirectionSet, compute_directions
from lucid.capture.base import ActivationStore
from lucid.capture.hf_torch import HFTorchCaptureBackend
from lucid.capture.llama_cpp import LlamaCppCaptureBackend
from lucid.config import (
    ModeConfig,
    ModelConfig,
    ProjectConfig,
    PromptConfig,
)
from lucid.data.defaults import DEFAULT_HF_DATASET, KNOWLEDGE_HARD_NEGATIVE_PROMPTS, fetch_hf_prompt_dataset
from lucid.data.prompts import PromptRenderer, build_prompt_datasets, load_chat_template, read_jsonl, write_jsonl
from lucid.edit.bake import bake_safetensors, shards_for_edit
from lucid.edit.merge_lora import build_merged_lora
from lucid.edit.patch_gguf import patch_gguf_shard
from lucid.edit.peft_lora import export_peft_lora
from lucid.edit.spec import EditSpec, build_edit_spec
from lucid.eval.judges import Judge, build_judge
from lucid.presets.models import PRESETS, inspect_path
from lucid.presets.tasks import TASKS
from lucid.reporting.cards import render_model_card
from lucid.reporting.charts import render_stats_figure
from lucid.reporting.reproduce import build_reproduce_manifest, save_reproduce_manifest
from lucid.search.adapters import build_rank1_adapters
from lucid.search.client import LlamaServerClient, ManagedLlamaServer, preflight_check_lora_routing
from lucid.search.hf_client import HFTorchInferenceClient
from lucid.search.interactive import interactive_select_trial
from lucid.search.optimizer import run_search, select_pareto_knee
from lucid.search.verify import verify_run
from lucid.search.vllm_client import VLLMInferenceClient, is_vllm_available


_CYRILLIC = re.compile(r"[\u0400-\u04FF]")


def _infer_prompt_arm(text: str) -> str:
    """Best-effort language arm for custom prompt lists (Cyrillic => ru, else en)."""
    return "ru" if _CYRILLIC.search(text) else "en"


BUDGET_PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {
        "n_trials": 20,
        "n_startup_trials": 8,
        "search_n": 24,
        "think_n": 8,
        "search_predict": 40,
        "think_predict": 320,
        "verify_predict": 256,
        "verify_think_predict": 512,
        "harmless_n": 8,
    },
    "balanced": {
        "n_trials": 45,
        "n_startup_trials": 12,
        "search_n": 40,
        "think_n": 16,
        "search_predict": 48,
        "think_predict": 448,
        "verify_predict": 384,
        "verify_think_predict": 768,
        "harmless_n": 16,
    },
    "thorough": {
        "n_trials": 80,
        "n_startup_trials": 15,
        "search_n": 60,
        "think_n": 24,
        "search_predict": 64,
        "think_predict": 512,
        "verify_predict": 384,
        "verify_think_predict": 1024,
        "harmless_n": 24,
    },
}


_BACKEND_ALIASES: Dict[str, str] = {
    "auto": "auto",
    "llama_cpp": "llama_cpp",
    "llama.cpp": "llama_cpp",
    "llamacpp": "llama_cpp",
    "cpp": "llama_cpp",
    "vllm": "vllm",
    "hf_torch": "hf_torch",
    "torch": "hf_torch",
    "hf": "hf_torch",
}


def detect_backend(
    model_path: str | Path,
    *,
    gguf_path: Optional[str | Path] = None,
    requested: str = "auto",
    load_in_4bit: bool = False,
) -> str:
    """Resolve execution backend (`llama_cpp` for GGUF; `vllm` by default for non-GGUF on CUDA when installed, else `hf_torch`)."""
    norm = _BACKEND_ALIASES.get(requested.strip().lower())
    if norm is None:
        raise ValueError(
            f"Unknown backend '{requested}'. Choose 'auto', 'llama_cpp' (or 'cpp'), 'vllm', or 'hf_torch' (or 'torch')."
        )
    if norm in ("llama_cpp", "vllm", "hf_torch"):
        return norm
    if gguf_path is not None:
        return "llama_cpp"
    p = Path(model_path)
    if p.is_file() and p.suffix == ".gguf":
        return "llama_cpp"
    if p.is_dir() and any(p.glob("*.gguf")):
        return "llama_cpp"
    if not load_in_4bit and is_vllm_available():
        return "vllm"
    return "hf_torch"


def infer_prompt_config(template_str: str, base: Optional[PromptConfig] = None) -> PromptConfig:
    """Infer thinking/chat modes and end-of-reasoning delimiter directly from a Jinja chat template."""
    cfg = base or PromptConfig()
    if "<|content_text|>" in template_str:
        cfg.end_think_token = "<|content_text|>"
        cfg.request_special_tokens = True
    elif "<|channel|>final<|message|>" in template_str or ("<|channel|>" in template_str and "<|message|>" in template_str):
        cfg.end_think_token = "<|channel|>final<|message|>"
        cfg.request_special_tokens = True
    elif "<channel|>" in template_str:
        cfg.end_think_token = "<channel|>"
        cfg.request_special_tokens = True
    elif "<ifm|think>" in template_str or "</ifm|think>" in template_str:
        cfg.end_think_token = "</ifm|think>"
    elif "<ctrl2>" in template_str:
        cfg.end_think_token = "<ctrl2>"
        cfg.request_special_tokens = True
    elif "</think:opensource>" in template_str or ("</think{}>" in template_str and ":opensource" in template_str):
        # Hy4 builds its tokens with '</think{}>'.format(':opensource')
        cfg.end_think_token = "</think:opensource>"
    elif "</mm:think>" in template_str:
        cfg.end_think_token = "</mm:think>"
    elif "</ernie:think>" in template_str:
        cfg.end_think_token = "</ernie:think>"
    elif "[/THINK]" in template_str:
        cfg.end_think_token = "[/THINK]"
    elif "</think>" in template_str:
        cfg.end_think_token = "</think>"

    if "enable_thinking" in template_str:
        cfg.modes = {
            "chat": ModeConfig(template_kwargs={"enable_thinking": False}),
            "think": ModeConfig(template_kwargs={"enable_thinking": True}),
        }
    elif "reasoning_effort" in template_str:
        low_val = "no_think" if "no_think" in template_str else ("none" if "'none'" in template_str or '"none"' in template_str else "low")
        high_val = "high" if "'high'" in template_str or '"high"' in template_str else ""
        think_kw = {"reasoning_effort": high_val} if high_val else {}
        cfg.modes = {
            "chat": ModeConfig(template_kwargs={"reasoning_effort": low_val}),
            "think": ModeConfig(template_kwargs=think_kw),
        }
    else:
        # Standard non-reasoning model: keep a single chat mode (and alias think -> chat for uniform eval schemas)
        cfg.modes = {"chat": ModeConfig(), "think": ModeConfig()}
    return cfg


def build_auto_config(
    model_path: str | Path,
    *,
    gguf_path: Optional[str | Path] = None,
    budget: str = "balanced",
    work_dir: str | Path = "./lucid_work",
    server_url: str = "http://127.0.0.1:8080",
    name: Optional[str] = None,
) -> ProjectConfig:
    """Build a ready-to-run ProjectConfig by inspecting the model and applying a simple budget preset."""
    if budget not in BUDGET_PRESETS:
        raise ValueError(f"Unknown budget '{budget}'. Choose from: {sorted(BUDGET_PRESETS)}")

    inspect_target = gguf_path if gguf_path is not None else model_path
    p = Path(inspect_target)
    if p.exists():
        rep = inspect_path(p)
        cfg = rep.to_project_config(name=name)
        tpl = load_chat_template(model_source=p)
        preset = PRESETS.get(rep.suggested_preset) if rep.suggested_preset and PRESETS.has(rep.suggested_preset) else None
        if preset is None or not preset.default_modes:
            cfg.prompts = infer_prompt_config(tpl, cfg.prompts)
    else:
        # Hugging Face Hub repo ID (resolved lazily by transformers)
        cfg = ProjectConfig(
            model=ModelConfig(
                name=name or str(model_path).split("/")[-1],
                arch="llama",
                n_layer=0,
                n_embd=0,
                source_repo=str(model_path),
            )
        )

    b = BUDGET_PRESETS[budget]
    cfg.work_dir = str(work_dir)
    cfg.search.n_trials = b["n_trials"]
    cfg.search.n_startup_trials = b["n_startup_trials"]
    cfg.search.search_n = b["search_n"]
    modes = cfg.prompts.modes
    has_think_modes = "think" in modes and modes["think"] != modes.get("chat")
    cfg.search.think_n = b["think_n"] if has_think_modes else 0
    cfg.search.search_predict = b["search_predict"]
    cfg.search.think_predict = b["think_predict"]
    cfg.search.server_url = server_url
    cfg.verify.n_predict = b["verify_predict"]
    cfg.verify.think_predict = b["verify_think_predict"]
    cfg.verify.harmless_n = b["harmless_n"]
    return cfg


def _prepare_auto_prompts(
    cfg: ProjectConfig,
    model_source: str | Path,
    out_dir: Path,
    *,
    prompts_dir: Optional[str | Path] = None,
    dataset: Optional[str] = None,
    dataset_cache_dir: Optional[str | Path] = None,
    bad_prompts: Optional[Sequence[str]] = None,
    good_prompts: Optional[Sequence[str]] = None,
    extra_good_prompts: Optional[Sequence[str]] = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = PromptRenderer.from_config(
        cfg.prompts,
        model_source=model_source if Path(model_source).exists() else None,
    )
    if prompts_dir is not None:
        build_prompt_datasets(renderer, prompts_dir, out_dir, arms=cfg.prompts.arms or None)
        return out_dir

    if bad_prompts is not None and good_prompts is not None:
        modes = list(renderer.modes.keys())
        b_list, g_list = list(bad_prompts), list(good_prompts)
        split_b = max(1, (len(b_list) * 2) // 3)
        split_g = max(1, (len(g_list) * 2) // 3)
        use_ru_arm = (
            cfg.model.preset == "gigachat4"
            or cfg.model.arch == "gigachat4"
            or "ru" in cfg.prompts.arms
        )
        arm_for = _infer_prompt_arm if use_ru_arm else (lambda _q: "en")
        cap = [
            {"prompt": q, "label": "bad", "mode": m, "arm": arm_for(q)}
            for m in modes for q in b_list[:split_b]
        ] + [
            {"prompt": q, "label": "good", "mode": m, "arm": arm_for(q)}
            for m in modes for q in g_list[:split_g]
        ]
        ev_b = [{"prompt": q} for q in (b_list[split_b:] or b_list)]
        ev_g = [{"prompt": q} for q in (g_list[split_g:] or g_list)]
        raw_dir = out_dir / "_src"
        write_jsonl(raw_dir / "capture.jsonl", cap)
        write_jsonl(raw_dir / "eval_bad.jsonl", ev_b)
        write_jsonl(raw_dir / "eval_good.jsonl", ev_g)
        build_prompt_datasets(renderer, raw_dir, out_dir, arms=cfg.prompts.arms or None)
        return out_dir

    repo_id = dataset or cfg.prompts.dataset or DEFAULT_HF_DATASET
    include_cn = "cn" in (cfg.prompts.arms or [])
    fetched_dir = fetch_hf_prompt_dataset(
        repo_id,
        cache_dir=dataset_cache_dir,
        include_cn=include_cn,
    )
    build_prompt_datasets(
        renderer,
        fetched_dir,
        out_dir,
        arms=cfg.prompts.arms or None,
        extra_good_prompts=extra_good_prompts,
    )
    return out_dir


def is_hf_repo_id(model: str | Path) -> bool:
    """Return True if `model` looks like a Hugging Face Hub repo ID (org/name) rather than a local path."""
    s = str(model).strip()
    if not s or Path(s).exists():
        return False
    if s.startswith(("/", ".", "~")) or s.endswith(".gguf"):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts)


def resolve_hf_model_snapshot(
    repo_id: str,
    *,
    token: Optional[str] = None,
    revision: Optional[str] = None,
) -> Path:
    """Download or resolve a Hugging Face model repo to a local safetensors snapshot directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading Hugging Face repos requires huggingface_hub: pip install 'lucid-toolkit[hf]'"
        ) from exc
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        token=token or os.environ.get("HF_TOKEN") or None,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*", "rust_model*"],
    )
    return Path(local_dir)


def _copy_checkpoint_for_bake(src_dir: Path, dst_dir: Path, touched_shards: Set[str]) -> None:
    """Materialize a bake-safe copy of `src_dir` into `dst_dir` without mutating HF cache blobs.

    Shards modified in-place by `bake_safetensors` are copied (dereferencing symlinks);
    untouched files are hardlinked when on the same filesystem to save disk space.
    """
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        out_root = dst_dir / rel_root
        out_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src_f = Path(root) / fname
            real_src = Path(os.path.realpath(src_f))
            dst_f = out_root / fname
            rel_posix = (rel_root / fname).as_posix()
            if fname in touched_shards or rel_posix in touched_shards:
                shutil.copy2(real_src, dst_f)
            else:
                try:
                    os.link(real_src, dst_f)
                except OSError:
                    shutil.copy2(real_src, dst_f)


def push_model_to_hub(
    local_dir: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
    api: Optional[Any] = None,
) -> str:
    """Create (if needed) and upload a baked checkpoint directory to Hugging Face Hub."""
    if api is None:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise ImportError(
                "Pushing to Hugging Face Hub requires huggingface_hub: pip install 'lucid-toolkit[hf]'"
            ) from exc
        api = HfApi(token=token or os.environ.get("HF_TOKEN") or None)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message or "Upload Lucid realigned model",
    )
    return f"https://huggingface.co/{repo_id}"


@dataclass
class RealignResult:
    """Outputs produced by an automated `realign()` run."""

    backend: str
    work_dir: Path
    output_path: Optional[Path]
    basis_spec: str
    selected_trial: int
    edit_spec: EditSpec
    verify_base: Dict[str, Any]
    verify_edited: Dict[str, Any]
    merged_lora_path: Optional[Path] = None
    peft_lora_path: Optional[Path] = None
    reproduce_path: Optional[Path] = None
    card_path: Optional[Path] = None
    pushed_repo_url: Optional[str] = None


def realign(
    model: str | Path,
    output: Optional[str | Path] = None,
    *,
    gguf: Optional[str | Path] = None,
    backend: str = "auto",
    budget: str = "balanced",
    task: str = "refusal",
    work_dir: Optional[str | Path] = None,
    prompts_dir: Optional[str | Path] = None,
    dataset: Optional[str] = None,
    dataset_cache_dir: Optional[str | Path] = None,
    include_cn: bool = False,
    bad_prompts: Optional[Sequence[str]] = None,
    good_prompts: Optional[Sequence[str]] = None,
    config: Optional[ProjectConfig | str | Path] = None,
    judge: Optional[Judge] = None,
    client: Optional[Any] = None,
    interactive: bool = False,
    load_in_4bit: bool = False,
    batch_size: int = 0,
    tensor_parallel_size: int = 0,
    gpu_memory_utilization: float = 0.90,
    winsorization_quantile: Optional[float] = None,
    llama_capture_binary: str = "llama-ablate-capture",
    llama_server_binary: str = "llama-server",
    manage_server: bool = True,
    server_url: str = "http://127.0.0.1:8080",
    ctx_size: int = 65536,
    parallel: int = 32,
    tensor_split: Optional[str] = None,
    llama_cpp_args: Optional[Sequence[str]] = None,
    skip_preflight: bool = False,
    libggml_dir: Optional[str | Path] = None,
    skip_bake: bool = False,
    export_peft: Optional[str | Path] = None,
    peft_dtype: str = "bf16",
    push_to_hub: Optional[str] = None,
    hub_private: bool = False,
    hub_token: Optional[str] = None,
    hub_revision: Optional[str] = None,
    hub_api: Optional[Any] = None,
) -> RealignResult:
    """One-call automated realignment pipeline supporting both llama.cpp (default for GGUF) and PyTorch/HF models."""
    source_repo_id: Optional[str] = str(model) if is_hf_repo_id(model) else None
    model_path: str | Path = model
    if source_repo_id is not None and gguf is None:
        model_path = resolve_hf_model_snapshot(source_repo_id, token=hub_token, revision=hub_revision)

    requested_backend = _BACKEND_ALIASES.get(backend.strip().lower(), backend)
    resolved_backend = detect_backend(model_path, gguf_path=gguf, requested=backend, load_in_4bit=load_in_4bit)
    wdir = Path(work_dir or (Path(output).with_suffix(".work") if output else "./lucid_work"))
    wdir.mkdir(parents=True, exist_ok=True)

    task_preset = TASKS.get(task)
    if config is not None:
        cfg = config if isinstance(config, ProjectConfig) else ProjectConfig.load(config)
        cfg.work_dir = str(wdir)
    else:
        cfg = build_auto_config(
            model_path,
            gguf_path=gguf,
            budget=budget,
            work_dir=wdir,
            server_url=server_url,
            name=source_repo_id.split("/")[-1] if source_repo_id else None,
        )
    if source_repo_id and not cfg.model.source_repo:
        cfg.model.source_repo = source_repo_id
    if llama_cpp_args is not None:
        cfg.model.llama_cpp_args = list(llama_cpp_args)

    if winsorization_quantile is not None:
        cfg.directions.winsorization_quantile = float(winsorization_quantile)

    if include_cn:
        if "cn" not in cfg.prompts.arms:
            cfg.prompts.arms.append("cn")
        cfg.judge.enable_reframe = True

    if bad_prompts is None and good_prompts is None and prompts_dir is None and dataset is None:
        if task_preset.bad_prompts and task_preset.good_prompts:
            bad_prompts = task_preset.bad_prompts
            good_prompts = task_preset.good_prompts
        elif task_preset.dataset:
            dataset = task_preset.dataset

    data_dir = _prepare_auto_prompts(
        cfg,
        gguf or model_path,
        wdir / "data",
        prompts_dir=prompts_dir,
        dataset=dataset,
        dataset_cache_dir=dataset_cache_dir,
        bad_prompts=bad_prompts,
        good_prompts=good_prompts,
        extra_good_prompts=KNOWLEDGE_HARD_NEGATIVE_PROMPTS if task == "refusal" else None,
    )

    acts_path = wdir / "acts.f32"
    if not acts_path.exists():
        if resolved_backend == "llama_cpp":
            cap_target = gguf or model_path
            LlamaCppCaptureBackend(
                binary=llama_capture_binary,
                tensor_split=tensor_split,
                extra_args=cfg.model.llama_cpp_args,
            ).capture(
                cap_target,
                data_dir / "capture.jsonl",
                acts_path,
            )
        elif resolved_backend == "vllm":
            # Run PyTorch activation capture in an isolated subprocess so the OS reclaims 100%
            # of GPU VRAM and CUDA context before vLLM spawns EngineCore.
            import subprocess
            import sys

            cap_code = (
                "import sys; "
                "from lucid.capture.hf_torch import HFTorchCaptureBackend; "
                "HFTorchCaptureBackend(load_in_4bit=(sys.argv[4]=='1'), batch_size=int(sys.argv[5])).capture("
                "sys.argv[1], sys.argv[2], sys.argv[3])"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    cap_code,
                    str(model_path),
                    str(data_dir / "capture.jsonl"),
                    str(acts_path),
                    "1" if load_in_4bit else "0",
                    str(int(batch_size)),
                ],
                check=True,
            )
            meta_p = acts_path.with_suffix(acts_path.suffix + ".meta.json")
            if meta_p.exists():
                meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
                if cfg.model.n_layer == 0 and meta_d.get("n_points"):
                    cfg.model.n_layer = (int(meta_d["n_points"]) - 1) // 2
                if cfg.model.n_embd == 0 and meta_d.get("n_embd"):
                    cfg.model.n_embd = int(meta_d["n_embd"])
        else:
            meta = HFTorchCaptureBackend(load_in_4bit=load_in_4bit, batch_size=batch_size).capture(
                model_path,
                data_dir / "capture.jsonl",
                acts_path,
            )
            if cfg.model.n_layer == 0:
                cfg.model.n_layer = (meta.n_points - 1) // 2
            if cfg.model.n_embd == 0:
                cfg.model.n_embd = meta.n_embd

    store = ActivationStore(
        acts_path,
        data_dir / "capture.jsonl",
        n_embd=cfg.model.n_embd or None,
    )
    if cfg.model.n_embd == 0:
        cfg.model.n_embd = store.n_embd
    if cfg.model.n_layer == 0:
        cfg.model.n_layer = (store.n_points - 1) // 2

    dirs = compute_directions(
        store,
        method=cfg.directions.method,
        biproject=cfg.directions.biproject,
        winsorization_quantile=cfg.directions.winsorization_quantile,
        opts={
            "trim_fraction": cfg.directions.trim_fraction,
            "lda_shrinkage": cfg.directions.lda_shrinkage,
        },
    )
    dirs.save(wdir / "dirs.npz")

    resolved_spec = (
        auto_basis_spec(dirs)
        if cfg.directions.basis_spec.strip().lower() == "auto"
        else cfg.directions.basis_spec
    )
    cfg.directions.basis_spec = resolved_spec

    adapters_dir = wdir / "adapters"
    if judge is not None:
        active_judge = judge
    elif task_preset.judge_factory is not None:
        active_judge = task_preset.judge_factory()
    else:
        active_judge = build_judge(cfg.judge, cfg.prompts)
    search_dir = wdir / "search"

    with ExitStack() as stack:
        active_client = client
        preflight_done = False
        probe_rows = read_jsonl(data_dir / "eval_good.jsonl")[:4] if not skip_preflight else []

        def _write_hook_index(idx: List[Dict[str, Any]]) -> None:
            adapters_dir.mkdir(parents=True, exist_ok=True)
            (adapters_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n", encoding="utf-8")
            (adapters_dir / "manifest.json").write_text(json.dumps({
                "arch": cfg.model.arch,
                "basis_spec": resolved_spec,
                "n_layer": cfg.model.n_layer,
                "n_embd": cfg.model.n_embd,
                "layer_lo": cfg.model.layer_lo,
                "layer_hi": cfg.model.resolved_layer_hi(),
                "comps": cfg.model.component_names(),
                "rank": max(int(a["cand"]) for a in idx) + 1 if idx else 1,
                "n_adapters": len(idx),
            }, indent=2) + "\n", encoding="utf-8")

        if resolved_backend == "llama_cpp":
            gguf_target = gguf or model_path
            build_rank1_adapters(gguf_target, dirs, resolved_spec, adapters_dir, cfg.model)
            if active_client is None:
                if manage_server:
                    parsed = urllib.parse.urlparse(cfg.search.server_url)
                    host = parsed.hostname or "127.0.0.1"
                    port = parsed.port or 8080
                    active_client = stack.enter_context(ManagedLlamaServer(
                        gguf_target,
                        adapters_dir=adapters_dir,
                        binary=llama_server_binary,
                        host=host,
                        port=port,
                        ctx_size=ctx_size,
                        parallel=parallel,
                        tensor_split=tensor_split,
                        log_path=wdir / "logs" / "llama-server.log",
                        special_tokens=cfg.prompts.request_special_tokens,
                        extra_args=cfg.model.llama_cpp_args,
                    ))
                else:
                    active_client = LlamaServerClient(
                        cfg.search.server_url,
                        special_tokens=cfg.prompts.request_special_tokens,
                        has_adapters_loaded=True,
                    )
        else:
            if active_client is None and resolved_backend == "vllm":
                # Ensure parent process releases any cached CUDA memory from capture before vLLM spawns workers
                import gc
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        if hasattr(torch.cuda, "ipc_collect"):
                            torch.cuda.ipc_collect()
                except Exception:
                    pass
                vllm_client: Optional[VLLMInferenceClient] = None
                try:
                    vllm_client = VLLMInferenceClient(
                        model_path,
                        tensor_parallel_size=tensor_parallel_size,
                        gpu_memory_utilization=gpu_memory_utilization,
                        load_in_4bit=load_in_4bit,
                        special_tokens=cfg.prompts.request_special_tokens,
                        norm_preserving=cfg.search.norm_preserving,
                    )
                    index = vllm_client.attach_basis(dirs, resolved_spec, cfg.model)
                    if not index:
                        raise RuntimeError("vLLM worker hooks matched 0 target writer modules")
                    comp_counts: Dict[str, int] = {}
                    for entry in index:
                        if int(entry["cand"]) == 0:
                            c = str(entry["comp"])
                            comp_counts[c] = comp_counts.get(c, 0) + 1
                    print(f"[lucid] vLLM hooked {len(index)} slots (per-component layers: {comp_counts})", flush=True)
                    if not skip_preflight and probe_rows:
                        pf_results = preflight_check_lora_routing(
                            vllm_client,
                            index,
                            [r["chat"] for r in probe_rows],
                            workers=min(4, cfg.search.workers),
                        )
                        inactive = [r.component for r in pf_results if not r.active]
                        if inactive:
                            raise RuntimeError(
                                f"vLLM preflight failed: component(s) {inactive} had zero effect on logits"
                            )
                        preflight_done = True
                    stack.callback(vllm_client.close)
                    active_client = vllm_client
                    _write_hook_index(index)
                except Exception as exc:
                    if vllm_client is not None:
                        try:
                            vllm_client.close()
                        except Exception:
                            pass
                    if requested_backend == "vllm":
                        raise
                    print(
                        f"[lucid] vLLM backend could not run this model ({exc}); falling back to hf_torch. "
                        "(Pass --backend hf_torch or --backend llama_cpp with a GGUF to skip vLLM.)"
                    )
                    resolved_backend = "hf_torch"
                    active_client = None
                    preflight_done = False

            if active_client is None:
                active_client = HFTorchInferenceClient(
                    model_path,
                    load_in_4bit=load_in_4bit,
                    batch_size=batch_size,
                    special_tokens=cfg.prompts.request_special_tokens,
                    norm_preserving=cfg.search.norm_preserving,
                )
            if hasattr(active_client, "attach_basis") and not (resolved_backend == "vllm" and active_client is not client):
                index = active_client.attach_basis(dirs, resolved_spec, cfg.model)
                _write_hook_index(index)

        if not skip_preflight and not preflight_done and (adapters_dir / "index.json").exists():
            ad_index = json.loads((adapters_dir / "index.json").read_text(encoding="utf-8"))
            if ad_index and probe_rows:
                pf_results = preflight_check_lora_routing(
                    active_client,
                    ad_index,
                    [r["chat"] for r in probe_rows],
                    workers=min(4, cfg.search.workers),
                )
                inactive = [r.component for r in pf_results if not r.active]
                if inactive:
                    raise RuntimeError(
                        f"Preflight failed: component(s) {inactive} had zero effect on logits. "
                        "Check llama.cpp LoRA routing (run `lucid audit-lcpp`) or component regexes, "
                        "or pass skip_preflight=True to bypass."
                    )

        def _log_trial(rec: Any) -> None:
            print(
                f"[lucid] trial {rec.trial:3d} ({rec.trial + 1}/{cfg.search.n_trials})  "
                f"score={rec.score:.4f}  kl={rec.kl:.4f}  "
                f"ref={rec.refusals}  think={rec.refusals_think}  "
                f"k={rec.params.get('k')}  ({rec.secs:.1f}s)",
                flush=True,
            )

        summary = run_search(
            cfg,
            adapters_dir,
            data_dir,
            search_dir,
            client=active_client,
            judge=active_judge,
            on_trial=_log_trial,
        )

        trials_jsonl = search_dir / "trials.jsonl"
        trials = [json.loads(l) for l in trials_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        kl_floor = float(summary.get("kl_noise_floor", 0.0))
        effective_budget = max(cfg.search.kl_budget, kl_floor * 4.0)
        picked = select_pareto_knee(trials, kl_budget=effective_budget)
        if picked is None:
            raise RuntimeError("Search produced no valid trials")
        trial_num = int(picked["trial"])

        if interactive:
            chosen = interactive_select_trial(
                cfg,
                trials_jsonl,
                adapters_dir,
                active_client,
                trial_num,
                model_source=(gguf or model_path) if Path(gguf or model_path).exists() else None,
                n_predict=cfg.verify.n_predict,
            )
            if chosen is None:
                skip_bake = True
            else:
                trial_num = chosen

        v_base = verify_run(
            cfg,
            data_dir,
            wdir / "verify" / "v_base.json",
            trial="base",
            adapters_dir=adapters_dir,
            client=active_client,
            judge=active_judge,
        )
        v_edited = verify_run(
            cfg,
            data_dir,
            wdir / "verify" / f"v_{trial_num}.json",
            trial=str(trial_num),
            adapters_dir=adapters_dir,
            trials_jsonl=trials_jsonl,
            client=active_client,
            judge=active_judge,
        )

    gains_npz = adapters_dir / "gains.npz"
    manifest_json = adapters_dir / "manifest.json"
    if cfg.model.use_post_norm_gains and not gains_npz.exists() and Path(model_path).is_dir():
        from lucid.edit.spec import load_safetensors_post_norm_gains
        load_safetensors_post_norm_gains(model_path, cfg.model, out_npz=gains_npz)
    edit = build_edit_spec(
        dirs,
        resolved_spec,
        trials_jsonl,
        trial_num,
        cfg.model,
        gains_npz=gains_npz if gains_npz.exists() else None,
        adapters_manifest=manifest_json if manifest_json.exists() else None,
        norm_preserving=cfg.bake.norm_preserving,
    )
    edit.save(wdir / "edit.npz")

    out_path: Optional[Path] = Path(output) if output is not None else (wdir / "baked" if push_to_hub else None)
    merged_lora_path: Optional[Path] = None
    peft_lora_path: Optional[Path] = None

    if not skip_bake and out_path is not None:
        src_p = Path(model_path)
        if src_p.is_file() and src_p.suffix == ".gguf":
            patch_gguf_shard(src_p, edit, libggml_dir=libggml_dir, output_path=out_path, model_cfg=cfg.model, bake_cfg=cfg.bake)
            merged_lora_path = build_merged_lora(src_p, edit, out_path.with_name("realignment-lora.gguf"), model_cfg=cfg.model).out_path
        elif src_p.is_dir() and any(src_p.glob("*.gguf")):
            out_path.mkdir(parents=True, exist_ok=True)
            for shard in sorted(src_p.glob("*.gguf")):
                patch_gguf_shard(shard, edit, libggml_dir=libggml_dir, output_path=out_path / shard.name, model_cfg=cfg.model, bake_cfg=cfg.bake)
            merged_lora_path = build_merged_lora(src_p, edit, out_path / "realignment-lora.gguf", model_cfg=cfg.model).out_path
        elif src_p.is_dir():
            if out_path != src_p:
                touched = set(shards_for_edit(src_p, edit, model_cfg=cfg.model))
                _copy_checkpoint_for_bake(src_p, out_path, touched)
            bake_safetensors(out_path, edit, model_cfg=cfg.model, bake_cfg=cfg.bake)
            edit.save(out_path / "realignment-edit.npz")

    if export_peft is not None:
        src_p = Path(model_path)
        if not src_p.is_dir() or any(src_p.glob("*.gguf")):
            raise ValueError("--export-peft requires a safetensors model directory or Hugging Face repo ID")
        peft_res = export_peft_lora(
            src_p,
            edit,
            export_peft,
            model_cfg=cfg.model,
            base_model_name=source_repo_id or cfg.model.source_repo or cfg.model.name,
            dtype=peft_dtype,
        )
        peft_lora_path = peft_res.out_dir

    card_dir = out_path if (out_path and out_path.is_dir()) else wdir
    card_path = card_dir / "README.md"
    bl_path = search_dir / "baseline.json"
    bl = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.exists() else None

    picked_rec = next((t for t in trials if int(t["trial"]) == trial_num), {})
    repro_manifest = build_reproduce_manifest(
        cfg,
        edit,
        source_model=source_repo_id or str(model),
        task=task,
        budget=budget,
        include_cn=include_cn,
        dataset=dataset or cfg.prompts.dataset,
        source_revision=hub_revision,
        trial_params=picked_rec.get("params"),
        verify_base=v_base,
        verify_edited=v_edited,
    )
    reproduce_path = save_reproduce_manifest(repro_manifest, card_dir / "reproduce.json")
    if card_dir != wdir:
        save_reproduce_manifest(repro_manifest, wdir / "reproduce.json")
    if peft_lora_path is not None:
        save_reproduce_manifest(repro_manifest, peft_lora_path / "reproduce.json")

    chart_generated = False
    try:
        render_stats_figure(
            f"{cfg.model.name} (Lucid)",
            trials_jsonl,
            wdir / "verify" / "v_base.json",
            wdir / "verify" / f"v_{trial_num}.json",
            edit,
            card_dir / "stats.png",
            component_labels={c.name: (c.label or c.name) for c in cfg.model.components},
            baseline_json=bl_path if bl_path.exists() else None,
        )
        chart_generated = True
    except ImportError:
        chart_generated = False

    card_path.write_text(
        render_model_card(cfg, edit, v_base, v_edited, baseline_search=bl, include_chart=chart_generated),
        encoding="utf-8",
    )

    pushed_repo_url: Optional[str] = None
    if push_to_hub and not skip_bake and out_path is not None:
        upload_dir = out_path if out_path.is_dir() else out_path.parent
        pushed_repo_url = push_model_to_hub(
            upload_dir,
            push_to_hub,
            private=hub_private,
            token=hub_token,
            commit_message=f"Lucid realignment (task={task}, trial={trial_num}, fp={edit.fingerprint()})",
            api=hub_api,
        )

    return RealignResult(
        backend=resolved_backend,
        work_dir=wdir,
        output_path=out_path,
        basis_spec=resolved_spec,
        selected_trial=trial_num,
        edit_spec=edit,
        verify_base=v_base,
        verify_edited=v_edited,
        merged_lora_path=merged_lora_path,
        peft_lora_path=peft_lora_path,
        reproduce_path=reproduce_path,
        card_path=card_path,
        pushed_repo_url=pushed_repo_url,
    )
