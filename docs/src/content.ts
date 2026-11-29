export const REPO_URL = "https://github.com/fakerybakery/lucid";
export const DOCS_URL = "https://lucid-toolkit.org/docs";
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
