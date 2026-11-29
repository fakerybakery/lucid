declare module "*.mdx" {
  import type { ComponentType } from "react";
  import type { MDXComponents } from "mdx/types";

  export const frontmatter: { title: string; description?: string };
  const Content: ComponentType<{ components?: MDXComponents }>;
  export default Content;
}
