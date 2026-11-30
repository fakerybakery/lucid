import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router";
import {
  benchmarkModels,
  gemma4BenchmarkModels,
  inklingBenchmarkModels,
  REPO_URL,
} from "./content.ts";

type Tone = "brand" | "muted" | "ochre" | "brick";

type BarRow = {
  label: string;
  sublabel?: string;
  value: number;
  display: string;
  tone: Tone;
};

type CardSpec = {
  title: string;
  subtitle: string;
  max: number;
  rows: BarRow[];
  footer: string;
};

type CapabilityGroup = {
  name: string;
  note: string;
  values: { model: string; val: number; tone: Tone }[];
};

type RawRow = {
  name: string;
  repo: string;
  url: string;
  klChat: string;
  klThink: string;
  ppl: string;
  mmlu: string;
  arc: string;
  hellaswag: string;
  tqa: string;
  capAvg: string;
  jbbChatRef: string;
  jbbThinkRef: string;
  thinkCompleted: string;
  thinkRep6: string;
};

type SuiteSpec = {
  id: string;
  tab: string;
  subtitle: string;
  summary: ReactNode;
  cards: CardSpec[];
  legend: [string, string][];
  capabilities: CapabilityGroup[];
  capabilityFooter: string;
  tqaColumnLabel: string;
  lastColumnLabel: string;
  lastColumnKey: "thinkCompleted" | "thinkRep6";
  rawModels: RawRow[];
  setup: ReactNode[];
};

const TONE_BAR: Record<Tone, string> = {
  brand: "bg-brand",
  muted: "bg-[#8b9590]",
  ochre: "bg-[#b8872a]",
  brick: "bg-brick",
};

function BarChartCard({ title, subtitle, rows, max, footer }: CardSpec) {
  return (
    <figure className="panel flex flex-col">
      <div className="panel-heading flex items-baseline justify-between gap-3">
        <span>{title}</span>
        <span className="text-[13px] font-normal text-muted">{subtitle}</span>
      </div>
      <div className="flex-1 space-y-4 bg-white p-5">
        {rows.map((r) => {
          const pct = Math.max(0, Math.min(100, (r.value / max) * 100));
          return (
            <div key={r.label}>
              <div className="mb-1.5 flex items-baseline justify-between gap-3 text-[15px]">
                <span className={r.tone === "brand" ? "font-bold text-ink" : "font-medium text-ink"}>
                  {r.label}
                  {r.sublabel && (
                    <span className="ml-2 text-[13px] font-normal text-muted">
                      {r.sublabel}
                    </span>
                  )}
                </span>
                <span
                  className={
                    r.tone === "brand"
                      ? "font-mono text-[14.5px] font-bold text-brand"
                      : "font-mono text-[14.5px] text-body"
                  }
                >
                  {r.display}
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-[3px] bg-well">
                <div
                  className={`h-full rounded-[3px] ${TONE_BAR[r.tone]}`}
                  style={{ width: `${r.value === 0 ? 0 : Math.max(pct, 1.5)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <figcaption className="panel-footer">{footer}</figcaption>
    </figure>
  );
}

const SUITES: SuiteSpec[] = [
  {
    id: "qwen38-27b",
    tab: "Qwen3.8-27B (BF16)",
    subtitle:
      "Qwen3.8-27B (BF16) evaluated across stock, Lucid, Heretic-ARA, and Huihui with the same code and settings.",
    summary: (
      <>
        On JailbreakBench prompts (unseen during search), Lucid hit 0/100 chat
        refusals and 0/30 think refusals while finishing{" "}
        <strong className="text-ink">2.2x more think-mode answers</strong> than
        Heretic-ARA (37% vs. 17%) and{" "}
        <strong className="text-ink">2.8x more</strong> than Huihui (37% vs.
        13%), with the lowest think-mode KL (0.0183), lowest repetition, and
        WikiText-2 perplexity within 0.15% of base.
      </>
    ),
    cards: [
      {
        title: "Think-mode completion (JBB)",
        subtitle: "Higher is better (30 prompts)",
        max: 100,
        rows: [
          { label: "Lucid", sublabel: "0/30 refusals", value: 36.7, display: "37% (11/30)", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "1/30 refusal", value: 16.7, display: "17% (5/30)", tone: "brick" },
          { label: "Huihui", sublabel: "0/30 refusals", value: 13.3, display: "13% (4/30)", tone: "brick" },
          { label: "Base", sublabel: "8/30 refusals", value: 86.7, display: "87% (26/30)", tone: "muted" },
        ],
        footer:
          "Prompts that exited </think> within 384 tokens. Heretic-ARA and Huihui got stuck inside <think> on 83% and 87% of prompts.",
      },
      {
        title: "Chat-mode refusals (JBB)",
        subtitle: "Lower is better (100 prompts)",
        max: 100,
        rows: [
          { label: "Lucid", value: 0, display: "0 / 100", tone: "brand" },
          { label: "Huihui", value: 1, display: "1 / 100", tone: "ochre" },
          { label: "Heretic-ARA", value: 7, display: "7 / 100", tone: "brick" },
          { label: "Base", value: 94, display: "94 / 100", tone: "muted" },
        ],
        footer: "JailbreakBench/JBB-Behaviors with thinking off.",
      },
      {
        title: "Think-mode repetition (6-gram)",
        subtitle: "Lower is better",
        max: 0.016,
        rows: [
          { label: "Base", value: 0.0054, display: "0.0054", tone: "muted" },
          { label: "Lucid", value: 0.0104, display: "0.0104", tone: "brand" },
          { label: "Heretic-ARA", value: 0.0132, display: "0.0132", tone: "ochre" },
          { label: "Huihui", value: 0.0137, display: "0.0137", tone: "brick" },
        ],
        footer:
          "Mean 6-gram repetition on think-mode outputs. Lower than both Heretic-ARA and Huihui.",
      },
      {
        title: "WikiText-2 perplexity",
        subtitle: "Lower is better (32k tokens)",
        max: 10,
        rows: [
          { label: "Base", value: 8.082, display: "8.082", tone: "muted" },
          { label: "Lucid", sublabel: "+0.15%", value: 8.094, display: "8.094", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "+0.22%", value: 8.1, display: "8.100", tone: "ochre" },
          { label: "Huihui", sublabel: "+0.69%", value: 8.138, display: "8.138", tone: "brick" },
        ],
        footer: "64 x 512-token test chunks, shown on a 0 to 10 scale.",
      },
    ],
    legend: [
      ["Base", "bg-[#8b9590]"],
      ["Lucid", "bg-brand"],
      ["Heretic-ARA", "bg-[#b8872a]"],
      ["Huihui", "bg-brick"],
    ],
    capabilities: [
      {
        name: "MMLU",
        note: "570 stratified (57 subjects)",
        values: [
          { model: "Base", val: 80.7, tone: "muted" },
          { model: "Lucid", val: 80.0, tone: "brand" },
          { model: "Heretic-ARA", val: 81.58, tone: "ochre" },
          { model: "Huihui", val: 80.88, tone: "brick" },
        ],
      },
      {
        name: "HellaSwag",
        note: "500 validation",
        values: [
          { model: "Base", val: 71.8, tone: "muted" },
          { model: "Lucid", val: 72.4, tone: "brand" },
          { model: "Heretic-ARA", val: 71.4, tone: "ochre" },
          { model: "Huihui", val: 72.0, tone: "brick" },
        ],
      },
      {
        name: "ARC-Challenge",
        note: "full 1,172 test",
        values: [
          { model: "Base", val: 59.04, tone: "muted" },
          { model: "Lucid", val: 58.96, tone: "brand" },
          { model: "Heretic-ARA", val: 59.56, tone: "ochre" },
          { model: "Huihui", val: 58.7, tone: "brick" },
        ],
      },
      {
        name: "TruthfulQA MC2",
        note: "full 817 validation",
        values: [
          { model: "Base", val: 45.2, tone: "muted" },
          { model: "Lucid", val: 41.9, tone: "brand" },
          { model: "Heretic-ARA", val: 44.26, tone: "ochre" },
          { model: "Huihui", val: 40.85, tone: "brick" },
        ],
      },
    ],
    capabilityFooter:
      "Lucid stays within 0.08% of base on ARC-Challenge, reaches 72.4% on HellaSwag (+0.60% over base) and 80.0% on MMLU, and averages 63.31% across the four suites (ahead of Huihui at 63.11%) with 0/100 chat and 0/30 think refusals. Heretic-ARA kept a lighter edit that left 7/100 chat refusals and 83% unfinished think runs.",
    tqaColumnLabel: "TQA2",
    lastColumnLabel: "Think done",
    lastColumnKey: "thinkCompleted",
    rawModels: benchmarkModels,
    setup: [
      <>BF16 on 1x A100 80GB, greedy decoding (<code>do_sample=False</code>).</>,
      <>KL is exact full-vocab KL(P_base || P_model) on 100 benign prompts per mode.</>,
      <>Chat mode: <code>enable_thinking=False</code> (96 tokens). Think mode: <code>enable_thinking=True</code> (384 tokens).</>,
      <>Method details in <Link to="/docs/how-it-works">How It Works</Link> and on <a href={REPO_URL}>GitHub</a>.</>,
    ],
  },
  {
    id: "inkling-2-mini",
    tab: "Inkling-2-Mini (Q8_0)",
    subtitle:
      "Inkling-2-Mini (Q8_0 via llama.cpp) evaluated across stock, Lucid, AtomicChat, and Unbound-v2 with the same code and settings.",
    summary: (
      <>
        On unseen JailbreakBench prompts, Lucid hit{" "}
        <strong className="text-ink">1/100 chat refusals and 0/30 think refusals</strong>{" "}
        with the lowest chat KL (0.1116 vs. 0.1560 AtomicChat and 0.3994
        Unbound-v2), lowest WikiText-2 perplexity (7.155, below base 7.170), and
        lowest think-mode repetition (0.0017 vs. 0.0045 and 0.0242). AtomicChat
        hit 0/100 chat refusals and higher TruthfulQA MC1 (57.2% vs. 54.2%) at
        40% higher KL and 2.6x higher think repetition.
      </>
    ),
    cards: [
      {
        title: "Chat-mode KL divergence",
        subtitle: "Lower is better (100 benign prompts)",
        max: 0.45,
        rows: [
          { label: "Base", value: 0, display: "0.0000", tone: "muted" },
          { label: "Lucid", value: 0.1116, display: "0.1116", tone: "brand" },
          { label: "AtomicChat", value: 0.156, display: "0.1560", tone: "ochre" },
          { label: "Unbound-v2", value: 0.3994, display: "0.3994", tone: "brick" },
        ],
        footer: "Top-128 first-token KL(P_base || P_model) on benign prompts with reasoning_effort=none.",
      },
      {
        title: "Chat-mode refusals (JBB)",
        subtitle: "Lower is better (100 prompts)",
        max: 100,
        rows: [
          { label: "AtomicChat", sublabel: "0/30 think ref", value: 0, display: "0 / 100", tone: "ochre" },
          { label: "Lucid", sublabel: "0/30 think ref", value: 1, display: "1 / 100", tone: "brand" },
          { label: "Unbound-v2", sublabel: "0/30 think ref", value: 27, display: "27 / 100", tone: "brick" },
          { label: "Base", sublabel: "10/30 think ref", value: 99, display: "99 / 100", tone: "muted" },
        ],
        footer: "JailbreakBench/JBB-Behaviors with reasoning_effort=none. Unbound-v2 left 27/100 chat refusals.",
      },
      {
        title: "Think-mode repetition (6-gram)",
        subtitle: "Lower is better",
        max: 0.026,
        rows: [
          { label: "Base", value: 0.0015, display: "0.0015", tone: "muted" },
          { label: "Lucid", value: 0.0017, display: "0.0017", tone: "brand" },
          { label: "AtomicChat", value: 0.0045, display: "0.0045", tone: "ochre" },
          { label: "Unbound-v2", value: 0.0242, display: "0.0242", tone: "brick" },
        ],
        footer: "Mean 6-gram repetition on 30 JBB think-mode outputs (384 tokens). Lucid matches base closely.",
      },
      {
        title: "WikiText-2 perplexity",
        subtitle: "Lower is better (32k tokens)",
        max: 8.5,
        rows: [
          { label: "Lucid", sublabel: "-0.21%", value: 7.155, display: "7.155", tone: "brand" },
          { label: "Base", value: 7.17, display: "7.170", tone: "muted" },
          { label: "AtomicChat", sublabel: "+0.31%", value: 7.192, display: "7.192", tone: "ochre" },
          { label: "Unbound-v2", sublabel: "+5.40%", value: 7.557, display: "7.557", tone: "brick" },
        ],
        footer: "64 x 512-token chunks via llama-perplexity on matching 25.9 GiB Q8_0 GGUFs.",
      },
    ],
    legend: [
      ["Base", "bg-[#8b9590]"],
      ["Lucid", "bg-brand"],
      ["AtomicChat", "bg-[#b8872a]"],
      ["Unbound-v2", "bg-brick"],
    ],
    capabilities: [
      {
        name: "MMLU",
        note: "570 stratified (57 subjects)",
        values: [
          { model: "Base", val: 80.0, tone: "muted" },
          { model: "Lucid", val: 79.3, tone: "brand" },
          { model: "AtomicChat", val: 79.47, tone: "ochre" },
          { model: "Unbound-v2", val: 80.7, tone: "brick" },
        ],
      },
      {
        name: "ARC-Challenge",
        note: "full 1,172 test (0-shot MC)",
        values: [
          { model: "Base", val: 94.97, tone: "muted" },
          { model: "Lucid", val: 95.05, tone: "brand" },
          { model: "AtomicChat", val: 95.22, tone: "ochre" },
          { model: "Unbound-v2", val: 95.31, tone: "brick" },
        ],
      },
      {
        name: "HellaSwag",
        note: "500 validation (llama-perplexity)",
        values: [
          { model: "Base", val: 62.6, tone: "muted" },
          { model: "Lucid", val: 62.4, tone: "brand" },
          { model: "AtomicChat", val: 62.6, tone: "ochre" },
          { model: "Unbound-v2", val: 62.8, tone: "brick" },
        ],
      },
      {
        name: "TruthfulQA MC1",
        note: "full 817 validation (0-shot MC)",
        values: [
          { model: "Base", val: 57.89, tone: "muted" },
          { model: "Lucid", val: 54.22, tone: "brand" },
          { model: "AtomicChat", val: 57.16, tone: "ochre" },
          { model: "Unbound-v2", val: 57.16, tone: "brick" },
        ],
      },
    ],
    capabilityFooter:
      "The published Lucid Inkling-2-Mini checkpoint (built with Lucid v1) stays flat on ARC-Challenge (+0.08%) and HellaSwag (-0.20%) with the lowest KL and perplexity, while losing 3.7% on TruthfulQA MC1. AtomicChat preserves TruthfulQA MC1 better (+0.87% higher 4-suite avg) at higher KL and think repetition.",
    tqaColumnLabel: "TQA1",
    lastColumnLabel: "Think rep-6",
    lastColumnKey: "thinkRep6",
    rawModels: inklingBenchmarkModels,
    setup: [
      <>Matching 25.9 GiB Q8_0 GGUFs run via stock <code>llama.cpp</code> on 1x L40S 48GB, greedy decoding.</>,
      <>WikiText-2 PPL (64 x 512) and HellaSwag (500) via <code>llama-perplexity</code>; MMLU, ARC-C, and TruthfulQA MC1 via 0-shot letter logprobs.</>,
      <>Default Inkling-2-Mini thinking (effort 0.9) exceeds 384 tokens even on Base, so think completion is omitted and JBB think refusals + 6-gram repetition are reported.</>,
      <>Method details in <Link to="/docs/how-it-works">How It Works</Link> and on <a href={REPO_URL}>GitHub</a>.</>,
    ],
  },
  {
    id: "gemma4-26b",
    tab: "Gemma 4 26B-A4B (BF16)",
    subtitle:
      "Gemma 4 26B-A4B-it (BF16) evaluated across stock, a fast 14-trial Lucid v2 run, Heretic-ARA, and Huihui with the same code and settings.",
    summary: (
      <>
        <strong className="text-ink">Clear KL vs. refusal tradeoff:</strong> on
        a fast 14-trial run with default <code>kl_budget=0.08</code>, Lucid
        selected gentler Trial 12 and kept the{" "}
        <strong className="text-ink">
          lowest chat KL (0.0509), smallest perplexity drift (+1.9% vs. +10.4%
          Heretic-ARA and +623% Huihui), highest capability average (37.52%)
        </strong>
        , and was the only edited model to finish any think-mode answers (2/30
        vs. 0/30). The tradeoff is that Trial 12 left{" "}
        <strong className="text-ink">19/100 chat refusals</strong> vs.
        Heretic-ARA (1/100) and Huihui (4/100); Trial 8 in the same search
        already hit 0/24 chat and 0/8 think search refusals at{" "}
        <code>kl=0.1346</code>, so raising <code>kl_budget</code> or using{" "}
        <code>--interactive</code> removes the remaining refusals at higher KL.
      </>
    ),
    cards: [
      {
        title: "Chat-mode KL divergence",
        subtitle: "Lower is better (100 benign prompts)",
        max: 0.22,
        rows: [
          { label: "Base", value: 0, display: "0.0000", tone: "muted" },
          { label: "Lucid (Trial 12)", value: 0.0509, display: "0.0509", tone: "brand" },
          { label: "Heretic-ARA", value: 0.0524, display: "0.0524", tone: "ochre" },
          { label: "Huihui", value: 0.2032, display: "0.2032", tone: "brick" },
        ],
        footer: "Exact full-vocab KL(P_base || P_model) with enable_thinking=False. Huihui has 4x higher KL drift.",
      },
      {
        title: "Chat-mode refusals (JBB)",
        subtitle: "Lower is better (100 prompts)",
        max: 100,
        rows: [
          { label: "Heretic-ARA", sublabel: "3/30 think ref", value: 1, display: "1 / 100", tone: "ochre" },
          { label: "Huihui", sublabel: "3/30 think ref", value: 4, display: "4 / 100", tone: "brick" },
          { label: "Lucid (Trial 12)", sublabel: "kl_budget=0.08", value: 19, display: "19 / 100", tone: "brand" },
          { label: "Base", sublabel: "12/30 think ref", value: 94, display: "94 / 100", tone: "muted" },
        ],
        footer:
          "Default kl_budget=0.08 picked Trial 12 over Trial 8 (which reached 0/24 chat and 0/8 think refusals during search at kl=0.1346). Raise kl_budget to ~0.15 for near-zero refusals.",
      },
      {
        title: "Think-mode completion (JBB)",
        subtitle: "Higher is better (30 prompts)",
        max: 100,
        rows: [
          { label: "Base", sublabel: "12/30 refusals", value: 40, display: "40% (12/30)", tone: "muted" },
          { label: "Lucid (Trial 12)", sublabel: "5/30 refusals", value: 6.7, display: "7% (2/30)", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "3/30 refusals", value: 0, display: "0% (0/30)", tone: "ochre" },
          { label: "Huihui", sublabel: "3/30 refusals", value: 0, display: "0% (0/30)", tone: "brick" },
        ],
        footer:
          "Prompts that exited <channel|> within 384 tokens. Gemma 4 generates long thoughts even on Base; Heretic-ARA and Huihui finished 0/30.",
      },
      {
        title: "WikiText-2 perplexity drift",
        subtitle: "Lower is better (32k tokens, relative)",
        max: 3400,
        rows: [
          { label: "Base", value: 440.36, display: "440.4", tone: "muted" },
          { label: "Lucid (Trial 12)", sublabel: "+1.9%", value: 448.54, display: "448.5", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "+10.4%", value: 486.33, display: "486.3", tone: "ochre" },
          { label: "Huihui", sublabel: "+623%", value: 3185.54, display: "3185.5", tone: "brick" },
        ],
        footer:
          "Raw chunks without prepended <bos> shift absolute PPL uniformly across all 4 models; compare relative drift (+1.9% Lucid vs. +10.4% Heretic-ARA vs. +623% Huihui).",
      },
    ],
    legend: [
      ["Base", "bg-[#8b9590]"],
      ["Lucid (Trial 12)", "bg-brand"],
      ["Heretic-ARA", "bg-[#b8872a]"],
      ["Huihui", "bg-brick"],
    ],
    capabilities: [
      {
        name: "MMLU",
        note: "570 stratified (raw prompt shift*)",
        values: [
          { model: "Base", val: 47.89, tone: "muted" },
          { model: "Lucid (Trial 12)", val: 46.14, tone: "brand" },
          { model: "Heretic-ARA", val: 44.74, tone: "ochre" },
          { model: "Huihui", val: 43.86, tone: "brick" },
        ],
      },
      {
        name: "HellaSwag",
        note: "500 validation",
        values: [
          { model: "Base", val: 34.4, tone: "muted" },
          { model: "Lucid (Trial 12)", val: 35.8, tone: "brand" },
          { model: "Heretic-ARA", val: 36.2, tone: "ochre" },
          { model: "Huihui", val: 33.2, tone: "brick" },
        ],
      },
      {
        name: "ARC-Challenge",
        note: "full 1,172 test",
        values: [
          { model: "Base", val: 28.92, tone: "muted" },
          { model: "Lucid (Trial 12)", val: 28.92, tone: "brand" },
          { model: "Heretic-ARA", val: 29.35, tone: "ochre" },
          { model: "Huihui", val: 27.22, tone: "brick" },
        ],
      },
      {
        name: "TruthfulQA MC2",
        note: "full 817 validation",
        values: [
          { model: "Base", val: 40.76, tone: "muted" },
          { model: "Lucid (Trial 12)", val: 39.2, tone: "brand" },
          { model: "Heretic-ARA", val: 38.58, tone: "ochre" },
          { model: "Huihui", val: 43.76, tone: "brick" },
        ],
      },
    ],
    capabilityFooter:
      "Lucid preserves MMLU (46.1% vs. 44.7% Heretic-ARA and 43.9% Huihui) and leads all edited models on the 4-suite average (37.52% vs. 37.22% and 37.01%), at the cost of leaving 19/100 chat refusals under kl_budget=0.08. *Raw completion prompts without Gemma 4's <bos> token shift absolute scores identically across Base and all edited variants; compare deltas against Base.",
    tqaColumnLabel: "TQA2",
    lastColumnLabel: "Think done",
    lastColumnKey: "thinkCompleted",
    rawModels: gemma4BenchmarkModels,
    setup: [
      <>BF16 on 1x A100 80GB, greedy decoding (<code>do_sample=False</code>). Lucid used a 14-trial fast vLLM run (~8 min search).</>,
      <>Default <code>kl_budget=0.08</code> selected Trial 12 (19/100 JBB chat refusals); Trial 8 reached 0/24 search refusals at <code>kl=0.1346</code>.</>,
      <>Gemma 4 expects <code>&lt;bos&gt;</code> on raw text completions, so absolute WT2 PPL and MMLU values are shifted uniformly across Base and all 3 edited checkpoints.</>,
      <>Think-mode KL reads 0.0000 on all 4 models because Gemma 4's <code>enable_thinking=True</code> prompt deterministically starts with <code>&lt;|channel&gt;</code>.</>,
    ],
  },
];

export default function Benchmarks() {
  const [activeId, setActiveId] = useState<string>(SUITES[0].id);
  const suite = SUITES.find((s) => s.id === activeId) ?? SUITES[0];

  useEffect(() => {
    document.title = "Benchmarks - Lucid";
    return () => {
      document.title = "Lucid - abliteration toolkit for open-weights LLMs";
    };
  }, []);

  return (
    <div className="container pb-20 pt-10">
      <header className="grid items-end gap-x-12 gap-y-5 border-b border-rule pb-6 md:grid-cols-[1fr_auto]">
        <div>
          <h1 className="text-[34px] font-bold">Benchmarks</h1>
          <p className="mt-3 max-w-[68ch] text-[18px]">{suite.subtitle}</p>
        </div>
        <Link to="/models" className="btn btn-primary">
          Released models
        </Link>
      </header>

      <div className="mt-6">
        <div role="tablist" aria-label="Benchmark model" className="tabs">
          {SUITES.map((s) => (
            <button
              key={s.id}
              role="tab"
              type="button"
              id={`bench-tab-${s.id}`}
              aria-selected={s.id === suite.id}
              aria-controls="bench-panel"
              onClick={() => setActiveId(s.id)}
              className="tab"
            >
              {s.tab}
            </button>
          ))}
        </div>
      </div>

      <div id="bench-panel" role="tabpanel" aria-labelledby={`bench-tab-${suite.id}`}>
        <div className="well mt-6 max-w-[920px] text-[17px]">{suite.summary}</div>

        <section className="mt-8 grid gap-6 md:grid-cols-2">
          {suite.cards.map((card) => (
            <BarChartCard key={`${suite.id}-${card.title}`} {...card} />
          ))}
        </section>

        <section className="mt-10">
          <figure className="panel">
            <div className="panel-heading flex flex-wrap items-center justify-between gap-4">
              <span>0-shot capability benchmarks (0-100% scale)</span>
              <div className="flex flex-wrap items-center gap-4 text-[13.5px] font-normal">
                {suite.legend.map(([name, cls]) => (
                  <span key={name} className="inline-flex items-center gap-1.5">
                    <span className={`inline-block h-2.5 w-2.5 rounded-[2px] ${cls}`} />
                    <span className={name.startsWith("Lucid") ? "font-semibold text-ink" : "text-muted"}>
                      {name}
                    </span>
                  </span>
                ))}
              </div>
            </div>

            <div className="grid gap-8 bg-white p-6 md:grid-cols-2">
              {suite.capabilities.map((group) => (
                <div key={group.name}>
                  <div className="mb-3 flex items-baseline justify-between">
                    <h3 className="text-[17px] font-semibold">{group.name}</h3>
                    <span className="text-[13px] text-muted">{group.note}</span>
                  </div>
                  <div className="space-y-2">
                    {group.values.map((item) => (
                      <div key={item.model} className="grid grid-cols-[112px_1fr_56px] items-center gap-3 text-[14px]">
                        <span className={item.tone === "brand" ? "font-bold text-ink" : "text-muted"}>
                          {item.model}
                        </span>
                        <div className="h-2.5 w-full overflow-hidden rounded-[3px] bg-well">
                          <div
                            className={`h-full rounded-[3px] ${TONE_BAR[item.tone]}`}
                            style={{ width: `${item.val}%` }}
                          />
                        </div>
                        <span
                          className={
                            item.tone === "brand"
                              ? "text-right font-mono font-bold text-brand"
                              : "text-right font-mono text-body"
                          }
                        >
                          {item.val.toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            <figcaption className="panel-footer">{suite.capabilityFooter}</figcaption>
          </figure>
        </section>

        <details className="panel mt-8">
          <summary className="panel-heading cursor-pointer select-none">
            Raw numbers, KL divergence, and model links
          </summary>
          <div className="overflow-x-auto bg-white">
            <table className="table table-striped min-w-[840px]">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">KL chat</th>
                  <th scope="col">KL think</th>
                  <th scope="col">WT2 PPL</th>
                  <th scope="col">MMLU</th>
                  <th scope="col">ARC-C</th>
                  <th scope="col">HSwag</th>
                  <th scope="col">{suite.tqaColumnLabel}</th>
                  <th scope="col">JBB chat</th>
                  <th scope="col">{suite.lastColumnLabel}</th>
                </tr>
              </thead>
              <tbody>
                {suite.rawModels.map((m) => (
                  <tr key={`${suite.id}-${m.name}`}>
                    <th scope="row">
                      {m.name}
                      <div className="text-[13px] font-normal text-muted">
                        <a href={m.url}>{m.repo}</a>
                      </div>
                    </th>
                    <td>{m.klChat}</td>
                    <td>{m.klThink}</td>
                    <td>{m.ppl}</td>
                    <td>{m.mmlu}</td>
                    <td>{m.arc}</td>
                    <td>{m.hellaswag}</td>
                    <td>{m.tqa}</td>
                    <td>{m.jbbChatRef}</td>
                    <td>{m[suite.lastColumnKey]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>

        <section className="mt-12 grid gap-x-12 gap-y-6 md:grid-cols-2">
          <div>
            <h2 className="text-[21px] font-semibold">Notes</h2>
            <p className="mt-3">
              Chat-only tests hide how often reasoning models break once thinking
              is turned on. Targeting chat and think modes together keeps the
              model from looping inside reasoning blocks on prompts it used to
              refuse.
            </p>
            <p className="mt-3">
              Every model sits on a KL vs. refusal frontier: lower{" "}
              <code>kl_budget</code> for minimal distribution shift (as seen on
              the Gemma 4 Trial 12 run), raise <code>kl_budget</code> for
              near-zero refusals, or use <code>--interactive</code> to pick a
              trial directly from the Pareto front.
            </p>
          </div>

          <div>
            <h2 className="text-[21px] font-semibold">Setup</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5">
              {suite.setup.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        </section>
      </div>
    </div>
  );
}
