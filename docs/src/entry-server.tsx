import { StrictMode } from "react";
import { renderToString } from "react-dom/server";
import { StaticRouter } from "react-router";
import App from "./App.tsx";

type Frontmatter = { title: string; description?: string };

const docs = import.meta.glob<Frontmatter>("./docs/*.mdx", {
  eager: true,
  import: "frontmatter",
});

export const routes: { path: string; title?: string; description?: string }[] = [
  { path: "/" },
  {
    path: "/models",
    title: "Models - Lucid",
    description: "Publicly released models abliterated with Lucid.",
  },
  {
    path: "/benchmarks",
    title: "Benchmarks - Lucid",
    description: "Apples-to-apples evaluations across Qwen3.8-27B, Inkling-2-Mini, and Gemma 4 26B-A4B.",
  },
  ...Object.entries(docs).map(([file, fm]) => {
    const slug = file.slice("./docs/".length, -".mdx".length);
    return {
      path: slug === "index" ? "/docs" : `/docs/${slug}`,
      title: `${fm.title} - Lucid docs`,
      description: fm.description,
    };
  }),
];

export function render(path: string) {
  return renderToString(
    <StrictMode>
      <StaticRouter location={path}>
        <App />
      </StaticRouter>
    </StrictMode>,
  );
}
