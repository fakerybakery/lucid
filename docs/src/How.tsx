import type { ReactNode } from "react";
import RoundingFigure from "./RoundingFigure.tsx";
import { CodeBlock } from "./Quickstart.tsx";
import { formats } from "./content.ts";

function Row({
  title,
  children,
  aside,
}: {
  title: string;
  children: ReactNode;
  aside: ReactNode;
}) {
  return (
    <div className="grid gap-x-12 gap-y-5 border-t border-rule-soft py-9 first:border-t-0 md:grid-cols-[5fr_7fr]">
      <div>
        <h3 className="text-[21px] font-semibold">{title}</h3>
        <div className="mt-3 space-y-3">{children}</div>
      </div>
      <div className="min-w-0">{aside}</div>
    </div>
  );
}

export default function How() {
  return (
    <section id="how" className="container pb-10">
      <h2 className="border-b border-rule pb-3 text-[30px] font-bold">
        How it works
      </h2>

      <Row
        title="Separate chat and think directions"
        aside={
          <div className="panel">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Method</th>
                  <th scope="col">Chat mode</th>
                  <th scope="col">Think mode</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Single refusal direction</th>
                  <td>
                    <span className="label label-ok">Complies</span>
                  </td>
                  <td>
                    <span className="label label-bad">Refuses or loops</span>
                  </td>
                </tr>
                <tr>
                  <th scope="row">Lucid multi-mode subspace</th>
                  <td>
                    <span className="label label-ok">Complies</span>
                  </td>
                  <td>
                    <span className="label label-ok">Complies</span>
                  </td>
                </tr>
              </tbody>
            </table>
            <div className="panel-footer">
              Single-direction abliteration often misses think mode or causes
              infinite reasoning loops.
            </div>
          </div>
        }
      >
        <p>
          Classic abliteration pulls out a single "refusal direction" and
          applies it across the model. On modern reasoning models, that often
          falls short because think mode and chat mode refuse in different ways
          and at different layers.
        </p>
        <p>
          Lucid measures both modes separately and removes a small set of
          directions that covers both at once, so you don't end up with a model
          that complies in chat mode while still refusing or looping when
          thinking is turned on.
        </p>
      </Row>

      <Row
        title="KL-guarded layer search"
        aside={
          <div className="panel">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">
                    <code>--budget</code>
                  </th>
                  <th scope="col">Trials</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">fast</th>
                  <td>20</td>
                </tr>
                <tr>
                  <th scope="row">
                    balanced{" "}
                    <span className="label label-ok ml-1.5">default</span>
                  </th>
                  <td>45</td>
                </tr>
                <tr>
                  <th scope="row">thorough</th>
                  <td>80</td>
                </tr>
              </tbody>
            </table>
            <div className="panel-footer">
              Pass <code>--interactive</code> if you want to inspect the Pareto
              frontier and chat live with candidate trials before baking.
            </div>
          </div>
        }
      >
        <p>
          Instead of guessing one global strength, Lucid searches over different
          strengths across layers automatically and scores every candidate on
          two objectives:
        </p>
        <ul className="space-y-1.5">
          <li>
            <span className="label label-ok mr-2">refusals</span>
            how many refusals are removed across chat and think prompts
          </li>
          <li>
            <span className="label mr-2 bg-ochre-tint text-ochre">KL drift</span>
            how much normal prompt outputs diverge from the base model
          </li>
        </ul>
      </Row>

      <Row
        title="Zero-rewrite search for large models"
        aside={
          <div className="panel">
            <div className="panel-heading">
              Hybrid workflow (GGUF search, full-precision bake)
            </div>
            <div>
              <CodeBlock
                code={`lucid run ./MyModel-FP8 \\
  --gguf ./MyModel-Q6_K.gguf \\
  -o ./MyModel-FP8-abliterated`}
              />
            </div>
            <div className="panel-footer">
              You can also run the full pipeline remotely on Hugging Face Jobs
              with <code>lucid hf-job</code>.
            </div>
          </div>
        }
      >
        <p>
          Each trial runs without rewriting the model weights, so searching
          stays fast and cheap even on 100B+ MoE models.
        </p>
        <p>
          For large checkpoints, you can search cheaply on a GGUF quant and bake
          the resulting edit back into the full BF16, FP8, or NVFP4 weights. On
          PyTorch checkpoints, <code>--load-in-4bit</code> reduces VRAM during
          capture and search while still baking at native precision.
        </p>
      </Row>

      <Row title="Error-diffusion rounding for quantized weights" aside={<RoundingFigure />}>
        <p>
          Saving the edit is where quantized models usually fight back. In FP8,
          FP4, or GGUF quants, a surgical edit is often smaller than half a
          rounding step, so plain rounding quietly undoes most of your work.
        </p>
        <p>
          Lucid uses error-diffusion rounding so small projections survive
          quantization instead of rounding back to zero.
        </p>
      </Row>

      <Row
        title="Native baking and standalone LoRA export"
        aside={
          <div className="panel">
            <table className="table table-striped table-hover">
              <thead>
                <tr>
                  <th scope="col" className="w-36">
                    Format
                  </th>
                  <th scope="col">Output</th>
                </tr>
              </thead>
              <tbody>
                {formats.map((f) => (
                  <tr key={f.name}>
                    <th scope="row">{f.name}</th>
                    <td>{f.how}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        }
      >
        <p>
          Lucid bakes directly back into BF16, FP8 (including UE8M0 block
          scales), NVFP4, MXFP8, or existing GGUF quants without upcasting to
          full precision.
        </p>
        <p>
          If you want to keep stock weights untouched, it also exports a
          standalone LoRA GGUF you can attach to any quant of the same model at
          runtime.
        </p>
      </Row>

      <Row
        title="Beyond refusal removal"
        aside={
          <div className="panel">
            <div className="panel-heading">Built-in presets or custom prompt files</div>
            <div className="divide-y divide-rule-soft">
              <CodeBlock code={`lucid run ./model-Q8_0.gguf -o ./out.gguf --task noslop`} />
              <CodeBlock
                code={`lucid run ./model-Q8_0.gguf -o ./out.gguf \\
  --bad prompts.txt --good benign.txt`}
              />
            </div>
          </div>
        }
      >
        <p>
          The same search and baking pipeline works for other contrastive
          behaviors. Lucid includes presets for <code>refusal</code> (default),{" "}
          <code>noslop</code>, <code>nosyco</code>, and <code>concise</code>.
        </p>
        <p>
          You can also pass your own target and baseline prompt files (or a
          custom judge in Python) to steer arbitrary behaviors.
        </p>
      </Row>
    </section>
  );
}
