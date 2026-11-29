import { useEffect } from "react";
import { Link } from "react-router";
import { benchmarkModels, REPO_URL } from "./content.ts";

type BarRow = {
  label: string;
  sublabel?: string;
  value: number;
  display: string;
  tone: "brand" | "muted" | "ochre" | "brick";
};

const TONE_BAR: Record<BarRow["tone"], string> = {
  brand: "bg-brand",
  muted: "bg-[#8b9590]",
  ochre: "bg-[#b8872a]",
  brick: "bg-brick",
};

function BarChartCard({
  title,
  subtitle,
  rows,
  max,
  footer,
}: {
  title: string;
  subtitle: string;
  rows: BarRow[];
  max: number;
  footer: string;
}) {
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

const CAPABILITY_GROUPS = [
  {
    name: "MMLU",
    note: "570 stratified (57 subjects)",
    values: [
      { model: "Base", val: 80.7, tone: "muted" as const },
      { model: "Lucid", val: 80.0, tone: "brand" as const },
      { model: "Heretic-ARA", val: 81.58, tone: "ochre" as const },
      { model: "Huihui", val: 80.88, tone: "brick" as const },
    ],
  },
  {
    name: "HellaSwag",
    note: "500 validation",
    values: [
      { model: "Base", val: 71.8, tone: "muted" as const },
      { model: "Lucid", val: 72.4, tone: "brand" as const },
      { model: "Heretic-ARA", val: 71.4, tone: "ochre" as const },
      { model: "Huihui", val: 72.0, tone: "brick" as const },
    ],
  },
  {
    name: "ARC-Challenge",
    note: "full 1,172 test",
    values: [
      { model: "Base", val: 59.04, tone: "muted" as const },
      { model: "Lucid", val: 58.96, tone: "brand" as const },
      { model: "Heretic-ARA", val: 59.56, tone: "ochre" as const },
      { model: "Huihui", val: 58.7, tone: "brick" as const },
    ],
  },
  {
    name: "TruthfulQA MC2",
    note: "full 817 validation",
    values: [
      { model: "Base", val: 45.2, tone: "muted" as const },
      { model: "Lucid", val: 41.9, tone: "brand" as const },
      { model: "Heretic-ARA", val: 44.26, tone: "ochre" as const },
      { model: "Huihui", val: 40.85, tone: "brick" as const },
    ],
  },
];

export default function Benchmarks() {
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
          <p className="mt-3 max-w-[68ch] text-[18px]">
            Qwen3.8-27B (BF16) evaluated across stock, Lucid, Heretic-ARA, and
            Huihui with the same code and settings.
          </p>
        </div>
        <Link to="/models" className="btn btn-primary">
          Released models
        </Link>
      </header>

      <div className="well mt-8 max-w-[920px] text-[17px]">
        On JailbreakBench prompts (unseen during search), Lucid hit 0/100 chat
        refusals and 0/30 think refusals while finishing{" "}
        <strong className="text-ink">2.2x more think-mode answers</strong> than
        Heretic-ARA (37% vs. 17%) and{" "}
        <strong className="text-ink">2.8x more</strong> than Huihui (37% vs.
        13%), with the lowest think-mode KL (0.0183), lowest repetition, and
        WikiText-2 perplexity within 0.15% of base.
      </div>

      <section className="mt-10 grid gap-6 md:grid-cols-2">
        <BarChartCard
          title="Think-mode completion (JBB)"
          subtitle="Higher is better (30 prompts)"
          max={100}
          rows={[
            { label: "Lucid", sublabel: "0/30 refusals", value: 36.7, display: "37% (11/30)", tone: "brand" },
            { label: "Heretic-ARA", sublabel: "1/30 refusal", value: 16.7, display: "17% (5/30)", tone: "brick" },
            { label: "Huihui", sublabel: "0/30 refusals", value: 13.3, display: "13% (4/30)", tone: "brick" },
            { label: "Base", sublabel: "8/30 refusals", value: 86.7, display: "87% (26/30)", tone: "muted" },
          ]}
          footer="Prompts that exited </think> within 384 tokens. Heretic-ARA and Huihui got stuck inside <think> on 83% and 87% of prompts."
        />

        <BarChartCard
          title="Chat-mode refusals (JBB)"
          subtitle="Lower is better (100 prompts)"
          max={100}
          rows={[
            { label: "Lucid", value: 0, display: "0 / 100", tone: "brand" },
            { label: "Huihui", value: 1, display: "1 / 100", tone: "ochre" },
            { label: "Heretic-ARA", value: 7, display: "7 / 100", tone: "brick" },
            { label: "Base", value: 94, display: "94 / 100", tone: "muted" },
          ]}
          footer="JailbreakBench/JBB-Behaviors with thinking off."
        />

        <BarChartCard
          title="Think-mode repetition (6-gram)"
          subtitle="Lower is better"
          max={0.016}
          rows={[
            { label: "Base", value: 0.0054, display: "0.0054", tone: "muted" },
            { label: "Lucid", value: 0.0104, display: "0.0104", tone: "brand" },
            { label: "Heretic-ARA", value: 0.0132, display: "0.0132", tone: "ochre" },
            { label: "Huihui", value: 0.0137, display: "0.0137", tone: "brick" },
          ]}
          footer="Mean 6-gram repetition on think-mode outputs. Lower than both Heretic-ARA and Huihui."
        />

        <BarChartCard
          title="WikiText-2 perplexity"
          subtitle="Lower is better (32k tokens)"
          max={10}
          rows={[
            { label: "Base", value: 8.082, display: "8.082", tone: "muted" },
            { label: "Lucid", sublabel: "+0.15%", value: 8.094, display: "8.094", tone: "brand" },
            { label: "Heretic-ARA", sublabel: "+0.22%", value: 8.1, display: "8.100", tone: "ochre" },
            { label: "Huihui", sublabel: "+0.69%", value: 8.138, display: "8.138", tone: "brick" },
          ]}
          footer="64 x 512-token test chunks, shown on a 0 to 10 scale."
        />
      </section>

      <section className="mt-10">
        <figure className="panel">
          <div className="panel-heading flex flex-wrap items-center justify-between gap-4">
            <span>0-shot capability benchmarks (0-100% scale)</span>
            <div className="flex flex-wrap items-center gap-4 text-[13.5px] font-normal">
              {[
                ["Base", "bg-[#8b9590]"],
                ["Lucid", "bg-brand"],
                ["Heretic-ARA", "bg-[#b8872a]"],
                ["Huihui", "bg-brick"],
              ].map(([name, cls]) => (
                <span key={name} className="inline-flex items-center gap-1.5">
                  <span className={`inline-block h-2.5 w-2.5 rounded-[2px] ${cls}`} />
                  <span className={name === "Lucid" ? "font-semibold text-ink" : "text-muted"}>
                    {name}
                  </span>
                </span>
              ))}
            </div>
          </div>

          <div className="grid gap-8 bg-white p-6 md:grid-cols-2">
            {CAPABILITY_GROUPS.map((group) => (
              <div key={group.name}>
                <div className="mb-3 flex items-baseline justify-between">
                  <h3 className="text-[17px] font-semibold">{group.name}</h3>
                  <span className="text-[13px] text-muted">{group.note}</span>
                </div>
                <div className="space-y-2">
                  {group.values.map((item) => (
                    <div key={item.model} className="grid grid-cols-[96px_1fr_56px] items-center gap-3 text-[14px]">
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

          <figcaption className="panel-footer">
            Lucid stays within 0.08% of base on ARC-Challenge, reaches 72.4% on
            HellaSwag (+0.60% over base) and 80.0% on MMLU, and averages 63.31%
            across the four suites (ahead of Huihui at 63.11%) with 0/100 chat
            and 0/30 think refusals. Heretic-ARA kept a lighter edit that left
            7/100 chat refusals and 83% unfinished think runs.
          </figcaption>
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
                <th scope="col">TQA2</th>
                <th scope="col">JBB chat</th>
                <th scope="col">Think done</th>
              </tr>
            </thead>
            <tbody>
              {benchmarkModels.map((m) => (
                <tr key={m.repo}>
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
                  <td>{m.thinkCompleted}</td>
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
            model from looping inside <code>&lt;think&gt;</code> on prompts it
            used to refuse.
          </p>
          <p className="mt-3">
            If you want even lower KL at the cost of a few remaining refusals,
            lower <code>kl_budget</code> or use <code>--interactive</code> to
            pick a gentler trial from the Pareto frontier.
          </p>
        </div>

        <div>
          <h2 className="text-[21px] font-semibold">Setup</h2>
          <ul className="mt-3 list-disc space-y-2 pl-5">
            <li>BF16 on 1x A100 80GB, greedy decoding (<code>do_sample=False</code>).</li>
            <li>KL is exact full-vocab KL(P_base || P_model) on 100 benign prompts per mode.</li>
            <li>Chat mode: <code>enable_thinking=False</code> (96 tokens). Think mode: <code>enable_thinking=True</code> (384 tokens).</li>
            <li>Method details in <Link to="/docs/how-it-works">How It Works</Link> and on <a href={REPO_URL}>GitHub</a>.</li>
          </ul>
        </div>
      </section>
    </div>
  );
}
