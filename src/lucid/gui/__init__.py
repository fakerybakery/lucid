"""Zero-dependency local web GUI for running Lucid without memorizing CLI flags."""

from lucid.gui.server import (
    LucidGuiServer,
    build_hf_job_argv,
    build_run_argv,
    detect_environment,
    format_cli_preview,
    inspect_model_target,
    load_pareto_summary,
    parse_trial_line,
    serve_gui,
)

__all__ = [
    "LucidGuiServer",
    "build_hf_job_argv",
    "build_run_argv",
    "detect_environment",
    "format_cli_preview",
    "inspect_model_target",
    "load_pareto_summary",
    "parse_trial_line",
    "serve_gui",
]
