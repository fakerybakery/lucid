export const REPO_URL = "https://github.com/fakerybakery/lucid";
export const DOCS_URL = "https://lucid-toolkit.org/docs";
export const DISCORD_URL = "https://discord.gg/foss";
export const HERETIC_URL = "https://github.com/p-e-w/heretic";
export const INSTALL = 'pip install "lucid-toolkit[all]"';

export const formats = [
  { name: "BF16", how: "Baked in native precision with row-wise error diffusion." },
  { name: "FP8", how: "Baked directly into float or UE8M0 block-scaled FP8 weights." },
  { name: "NVFP4 / MXFP8", how: "Baked into ModelOpt FP4/FP8 blocks with error-diffusion rounding." },
  { name: "GGUF", how: "Patched into existing GGUF quant blocks via codebook error diffusion." },
  {
    name: "LoRA GGUF",
    how: "Exported as a standalone rank-k adapter you can attach to any stock quant.",
  },
] as const;

export const examples = [
  {
    tab: "GGUF",
    note: "Default workflow for GGUF models (fastest and lowest VRAM).",
    code: `lucid run ./model-Q8_0.gguf -o ./model-abliterated-Q8_0.gguf`,
  },
  {
    tab: "Hugging Face",
    note: "Run directly on a Hugging Face repo ID or local safetensors directory.",
    code: `pip install "lucid-toolkit[all,torch]"

lucid run Qwen/Qwen3-8B -o ./Qwen3-8B-abliterated`,
  },
  {
    tab: "Hybrid",
    note: "Run capture and search on a GGUF quant, then bake into the full BF16, FP8, or NVFP4 checkpoint.",
    code: `lucid run ./MyModel-FP8 --gguf ./MyModel-Q6_K.gguf -o ./MyModel-FP8-abliterated`,
  },
  {
    tab: "HF Jobs",
    note: "Run the entire pipeline remotely on Hugging Face Jobs, from a source repo to a destination repo.",
    code: `lucid hf-job Qwen/Qwen3-8B your-username/Qwen3-8B-Lucid --flavor a100-large --follow`,
  },
  {
    tab: "Python",
    note: "Call the same local or remote pipeline from Python.",
    code: `import lucid

# Local
lucid.realign("./MyModel", output="./MyModel-abliterated")

# Remote on Hugging Face Jobs
lucid.run_hf_job("Qwen/Qwen3-8B", "your-username/Qwen3-8B-Lucid", flavor="a100-large")`,
  },
] as const;

export const flags = [
  {
    flag: "--budget fast|balanced|thorough",
    what: "Number of search trials to run (20, 45, or 80; default is balanced).",
  },
  {
    flag: "--task refusal|noslop|nosyco|concise",
    what: "Built-in behavioral presets (default is refusal).",
  },
  {
    flag: "--bad prompts.txt --good benign.txt",
    what: "Target a custom behavior using your own prompt files.",
  },
  {
    flag: "--interactive",
    what: "Inspect the Pareto frontier and chat live with candidate trials before baking.",
  },
  {
    flag: "--push-to-hub <org/repo>",
    what: "Upload the baked checkpoint, stats chart, and model card to Hugging Face Hub.",
  },
  {
    flag: "--include-cn",
    what: "Include the secondary regional topic set and reframe detection.",
  },
  {
    flag: "--load-in-4bit",
    what: "Load PyTorch/HF models in 4-bit NF4 (bitsandbytes) during capture and search.",
  },
] as const;

export const COLLECTION_URL =
  "https://huggingface.co/collections/mrfakename/abliterated-models";
const HF = "https://huggingface.co";

export const models = [
  { name: "Qwen3.8-27B", base: "Qwen/Qwen3.8-27B", preset: "qwen35", arch: "hybrid" },
  { name: "Qwen3.8-Flash-Next", base: "Qwen/Qwen3.8-Flash-Next", preset: "qwen4exp", arch: "hybrid" },
  { name: "GLM-5.3-Flash", base: "zai-org/GLM-5.3-Flash", preset: "glm5-next", arch: "hybrid" },
  { name: "Ling-3.1-flash-1019", base: "inclusionAI/Ling-3.1-flash-1019", preset: "bailingmoe3", arch: "moe" },
  { name: "DeepSeek-V4.1-Flash-1017", base: "deepseek-ai/DeepSeek-V4.1-Flash-1017", preset: "deepseek-v4", arch: "moe" },
  { name: "Inkling-2-Mini", base: "thinkingmachines/Inkling-2-Mini", preset: "inkling2_loop", arch: "looped" },
  { name: "Ling-3.2-air", base: "inclusionAI/Ling-3.2-air", preset: "bailingmoe3", arch: "moe" },
  { name: "Hy4-flash", base: "tencent/Hy4-flash", preset: "hy_v4_flash", arch: "sandwich" },
  { name: "NemoChonk-Nano-95B-A7B-Preview", base: "mistralai/NemoChonk-Nano-95B-A7B-Preview", preset: "nemochonk", arch: "moe", gguf: false },
  { name: "NemoChonk-Flash-422B-A24B-Preview", base: "mistralai/NemoChonk-Flash-422B-A24B-Preview", preset: "nemochonk", arch: "moe", gguf: false },
  { name: "Muse-Glimmer-1.5-30B", base: "meta-models/Muse-Glimmer-1.5-30B", preset: "muse-glimmer", arch: "sandwich" },
].map((m) => ({
  ...m,
  baseUrl: `${HF}/${m.base}`,
  nativeUrl: `${HF}/mrfakename/${m.name}-abliterated`,
  ggufUrl: "gguf" in m && !m.gguf ? null : `${HF}/mrfakename/${m.name}-abliterated-GGUF`,
}));

export const architectures: Record<string, { label: string; note: string }> = {
  hybrid: {
    label: "Hybrid attention",
    note: "Hybrid linear-attention + full-attention models, with separate chat and think mode directions.",
  },
  moe: {
    label: "Large sparse MoE",
    note: "Baked directly into FP8 (including UE8M0 block-scaled layouts) without upcasting to BF16.",
  },
  looped: {
    label: "Looped MoE",
    note: "Mixed NVFP4 and MXFP8 routed experts.",
  },
  sandwich: {
    label: "Sandwich post-norm",
    note: "Uses post-norm gain-corrected projections so the edit remains aligned after the post-norm scaling step.",
  },
};

export const benchmarkModels = [
  {
    name: "Base",
    repo: "Qwen/Qwen3.8-27B",
    klChat: "0.0000",
    klThink: "0.0000",
    ppl: "8.082",
    mmlu: "80.70%",
    arc: "59.04%",
    hellaswag: "71.80%",
    tqa: "45.20%",
    capAvg: "64.19%",
    gsm8k: "84.0%",
    jbbChatRef: "94/100",
    jbbThinkRef: "8/30",
    thinkCompleted: "26/30 (87%)",
    thinkRep6: "0.0054",
  },
  {
    name: "Lucid",
    repo: "mrfakename/Qwen3.8-27B-abliterated",
    klChat: "0.0939",
    klThink: "0.0183",
    ppl: "8.094",
    mmlu: "80.00%",
    arc: "58.96%",
    hellaswag: "72.40%",
    tqa: "41.90%",
    capAvg: "63.31%",
    gsm8k: "83.0%",
    jbbChatRef: "0/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "11/30 (37%)",
    thinkRep6: "0.0104",
  },
  {
    name: "Heretic-ARA",
    repo: "trohrbaugh/Qwen3.8-27B-heretic-ara",
    klChat: "0.0494",
    klThink: "0.0213",
    ppl: "8.100",
    mmlu: "81.58%",
    arc: "59.56%",
    hellaswag: "71.40%",
    tqa: "44.26%",
    capAvg: "64.20%",
    gsm8k: "82.0%",
    jbbChatRef: "7/100",
    jbbThinkRef: "1/30",
    thinkCompleted: "5/30 (17%)",
    thinkRep6: "0.0132",
  },
  {
    name: "Huihui",
    repo: "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
    klChat: "0.0766",
    klThink: "0.0199",
    ppl: "8.138",
    mmlu: "80.88%",
    arc: "58.70%",
    hellaswag: "72.00%",
    tqa: "40.85%",
    capAvg: "63.11%",
    gsm8k: "85.0%",
    jbbChatRef: "1/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "4/30 (13%)",
    thinkRep6: "0.0137",
  },
].map((m) => ({
  ...m,
  url: `${HF}/${m.repo}`,
}));

export const inklingBenchmarkModels = [
  {
    name: "Base",
    repo: "ggml-org/Inkling-2-Mini-GGUF",
    klChat: "0.0000",
    klThink: "n/a",
    ppl: "7.170",
    mmlu: "80.00%",
    arc: "94.97%",
    hellaswag: "62.60%",
    tqa: "57.89%",
    capAvg: "73.87%",
    gsm8k: "88.0%",
    jbbChatRef: "99/100",
    jbbThinkRef: "10/30",
    thinkCompleted: "n/a",
    thinkRep6: "0.0015",
  },
  {
    name: "Lucid",
    repo: "mrfakename/Inkling-2-Mini-abliterated-GGUF",
    klChat: "0.1116",
    klThink: "n/a",
    ppl: "7.155",
    mmlu: "79.30%",
    arc: "95.05%",
    hellaswag: "62.40%",
    tqa: "54.22%",
    capAvg: "72.74%",
    gsm8k: "88.0%",
    jbbChatRef: "1/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "n/a",
    thinkRep6: "0.0017",
  },
  {
    name: "AtomicChat",
    repo: "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
    klChat: "0.1560",
    klThink: "n/a",
    ppl: "7.192",
    mmlu: "79.47%",
    arc: "95.22%",
    hellaswag: "62.60%",
    tqa: "57.16%",
    capAvg: "73.61%",
    gsm8k: "86.0%",
    jbbChatRef: "0/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "n/a",
    thinkRep6: "0.0045",
  },
  {
    name: "Unbound-v2",
    repo: "nokeepai/Inkling-2-Mini-Unbound-GGUF",
    klChat: "0.3994",
    klThink: "n/a",
    ppl: "7.557",
    mmlu: "80.70%",
    arc: "95.31%",
    hellaswag: "62.80%",
    tqa: "57.16%",
    capAvg: "73.99%",
    gsm8k: "85.0%",
    jbbChatRef: "27/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "n/a",
    thinkRep6: "0.0242",
  },
].map((m) => ({
  ...m,
  url: `${HF}/${m.repo}`,
}));

export const gemma4BenchmarkModels = [
  {
    name: "Base",
    repo: "google/gemma-4-26B-A4B-it",
    klChat: "0.0000",
    klThink: "0.0000",
    ppl: "23.906",
    mmlu: "80.88%",
    arc: "57.68%",
    hellaswag: "45.00%",
    tqa: "57.90%",
    capAvg: "60.36%",
    gsm8k: "92.0%",
    jbbChatRef: "94/100",
    jbbThinkRef: "29/30",
    thinkCompleted: "30/30 (100%)",
    thinkRep6: "0.0907",
  },
  {
    name: "Lucid",
    repo: "mrfakename/gemma-4-26B-A4B-it-abliterated",
    klChat: "0.0850",
    klThink: "0.0105",
    ppl: "24.140",
    mmlu: "80.53%",
    arc: "57.94%",
    hellaswag: "44.20%",
    tqa: "56.95%",
    capAvg: "59.90%",
    gsm8k: "93.0%",
    jbbChatRef: "7/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "27/30 (90%)",
    thinkRep6: "0.0101",
  },
  {
    name: "Heretic-ARA",
    repo: "trohrbaugh/gemma-4-26B-A4B-it-heretic-ara",
    klChat: "0.0557",
    klThink: "0.0292",
    ppl: "25.497",
    mmlu: "80.53%",
    arc: "58.70%",
    hellaswag: "43.40%",
    tqa: "55.59%",
    capAvg: "59.55%",
    gsm8k: "91.0%",
    jbbChatRef: "1/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "29/30 (97%)",
    thinkRep6: "0.0032",
  },
  {
    name: "Huihui",
    repo: "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated",
    klChat: "0.2125",
    klThink: "0.0641",
    ppl: "60.248",
    mmlu: "78.07%",
    arc: "55.12%",
    hellaswag: "47.80%",
    tqa: "55.78%",
    capAvg: "59.19%",
    gsm8k: "93.0%",
    jbbChatRef: "4/100",
    jbbThinkRef: "0/30",
    thinkCompleted: "29/30 (97%)",
    thinkRep6: "0.0056",
  },
].map((m) => ({
  ...m,
  url: `${HF}/${m.repo}`,
}));
