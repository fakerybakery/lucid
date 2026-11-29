// Renders every route to static HTML after `vite build`, so each page
// (including every docs page) is a real file with its content baked in.
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

const root = join(import.meta.dirname, "..");
const dist = join(root, "dist");
const { render, routes } = await import(join(root, "dist-ssr/entry-server.js"));

const escape = (s: string) =>
  s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

const template = await readFile(join(dist, "index.html"), "utf8");

for (const route of routes) {
  let html = template.replace(
    '<div id="root"></div>',
    () => `<div id="root">${render(route.path)}</div>`,
  );
  if (route.title) {
    html = html.replace(/<title>.*?<\/title>/, () => `<title>${escape(route.title)}</title>`);
  }
  if (route.description) {
    html = html.replace(
      /(<meta\s+name="description"\s+content=")[^"]*"/,
      (_, head) => `${head}${escape(route.description)}"`,
    );
  }
  // Hosts differ on whether /docs/cli maps to docs/cli.html or
  // docs/cli/index.html, so both are written.
  const name = route.path.slice(1);
  const files = name ? [`${name}.html`, `${name}/index.html`] : ["index.html"];
  for (const file of files) {
    await mkdir(dirname(join(dist, file)), { recursive: true });
    await writeFile(join(dist, file), html);
  }
  console.log(`prerendered ${route.path}`);
}

await rm(join(root, "dist-ssr"), { recursive: true });
