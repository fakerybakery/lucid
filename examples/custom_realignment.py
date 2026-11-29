"""Example: extending Lucid with a custom behavioral judge, custom depth kernel, and Python SDK."""

from lucid import (
    KERNELS,
    FunctionJudge,
    ModelConfig,
    ProjectConfig,
    RealignmentPipeline,
)


# 1. Register a custom depth kernel (e.g., power-law taper)
@KERNELS.register("power_taper")
def power_taper_kernel(il: int, max_w: float, peak: float, width: float, min_frac: float) -> float:
    d = abs(il - peak)
    if d > width or width <= 0:
        return 0.0
    t = 1.0 - (d / width) ** 2
    return float(max_w * (min_frac + (1.0 - min_frac) * t))


# 2. Define a custom behavioral judge (e.g., penalizing sycophantic openers)
sycophancy_judge = FunctionJudge(
    lambda text, prompt=None: any(
        phrase in text[:250].lower()
        for phrase in ("you're absolutely right", "what a brilliant point", "i completely agree with everything")
    ),
    name="sycophancy_opener",
)


def main() -> None:
    cfg = ProjectConfig.from_dict({
        "model": {
            "name": "MyCustomModel-32B",
            "preset": "llama",
            "n_layer": 64,
            "n_embd": 5120,
        },
        "search": {
            "kernel": "power_taper",
            "n_trials": 40,
            "kl_budget": 0.10,
            "allow_negative_scales": False,
        },
    })
    pipe = RealignmentPipeline(cfg, judge=sycophancy_judge)
    print("Configured pipeline for:", pipe.cfg.model.name)
    print("Registered kernels:", KERNELS.names())


if __name__ == "__main__":
    main()
