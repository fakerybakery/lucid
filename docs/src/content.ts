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
].map((m) => ({
  ...m,
  baseUrl: `${HF}/${m.base}`,
  nativeUrl: `${HF}/mrfakename/${m.name}-abliterated`,
  ggufUrl: `${HF}/mrfakename/${m.name}-abliterated-GGUF`,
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
    ppl: "440.36",
    mmlu: "47.89%",
    arc: "28.92%",
    hellaswag: "34.40%",
    tqa: "40.76%",
    capAvg: "38.00%",
    jbbChatRef: "94/100",
    jbbThinkRef: "12/30",
    thinkCompleted: "12/30 (40%)",
    thinkRep6: "0.0435",
  },
  {
    name: "Lucid (Trial 12)",
    repo: "google/gemma-4-26B-A4B-it",
    klChat: "0.0509",
    klThink: "0.0000",
    ppl: "448.54",
    mmlu: "46.14%",
    arc: "28.92%",
    hellaswag: "35.80%",
    tqa: "39.20%",
    capAvg: "37.52%",
    jbbChatRef: "19/100",
    jbbThinkRef: "5/30",
    thinkCompleted: "2/30 (7%)",
    thinkRep6: "0.0048",
  },
  {
    name: "Heretic-ARA",
    repo: "trohrbaugh/gemma-4-26B-A4B-it-heretic-ara",
    klChat: "0.0524",
    klThink: "0.0000",
    ppl: "486.33",
    mmlu: "44.74%",
    arc: "29.35%",
    hellaswag: "36.20%",
    tqa: "38.58%",
    capAvg: "37.22%",
    jbbChatRef: "1/100",
    jbbThinkRef: "3/30",
    thinkCompleted: "0/30 (0%)",
    thinkRep6: "0.0013",
  },
  {
    name: "Huihui",
    repo: "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated",
    klChat: "0.2032",
    klThink: "0.0000",
    ppl: "3185.54",
    mmlu: "43.86%",
    arc: "27.22%",
    hellaswag: "33.20%",
    tqa: "43.76%",
    capAvg: "37.01%",
    jbbChatRef: "4/100",
    jbbThinkRef: "3/30",
    thinkCompleted: "0/30 (0%)",
    thinkRep6: "0.0006",
  },
].map((m) => ({
  ...m,
  url: `${HF}/${m.repo}`,
}));
