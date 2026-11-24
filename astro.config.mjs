import { defineConfig } from "astro/config";

import mdx from "@astrojs/mdx";
import { unified } from "@astrojs/markdown-remark";
import remarkMath from "remark-math";
import remarkDirective from "remark-directive";
import rehypeKatex from "rehype-katex";
import rehypeSpanKorean from "./src/utils/rehype-span-korean";
import rehypeBetterTooltips from "./src/utils/rehype-better-tooltips";

import sitemap from "@astrojs/sitemap";

import vercel from "@astrojs/vercel";
import remarkDirectiveToHtml from "./src/utils/remark-directive-to-html";
import remarkProjectFile from "./src/utils/remark-project-file";

// https://astro.build/config
export default defineConfig({
  site: "https://analog.garden/",
  integrations: [
    mdx(),
    // the explorer fragments are not pages
    sitemap({ filter: page => !page.includes("/explore/") })
  ],
  markdown: {
    processor: unified({
      remarkPlugins: [
        remarkMath,
        remarkDirective,
        remarkDirectiveToHtml,
        remarkProjectFile
      ],
      rehypePlugins: [rehypeKatex, rehypeBetterTooltips]
    })
  },
  adapter: vercel({
    imageService: true,
    isr: {
      expiration: 60 * 60 * 24
    },
    webAnalytics: {
      enabled: true
    }
  })
});
