import { getCollection } from "astro:content";

export interface PageLink {
  id: string;
  href: string;
  title: string;
  excerpt: string;
  kind: "page" | "post";
}

const pages: PageLink[] = [
  {
    id: "/",
    href: "/",
    title: "home",
    excerpt: "name, pronouns and a map of this site.",
    kind: "page"
  },
  {
    id: "/about",
    href: "/about",
    title: "about",
    excerpt: "a doll built with obsolete parts.",
    kind: "page"
  },
  {
    id: "/blog",
    href: "/blog",
    title: "blog",
    excerpt: "all the posts, oldest first.",
    kind: "page"
  },
  {
    id: "/contacts",
    href: "/contacts",
    title: "contacts",
    excerpt: "ways to reach lumi.",
    kind: "page"
  },
  {
    id: "/changelog",
    href: "/changelog",
    title: "changelog",
    excerpt: "what changed on this site, straight from git.",
    kind: "page"
  }
];

/** Every internal page of the site, used by the graph and the hover cards. */
export async function getPageLinks(): Promise<PageLink[]> {
  const posts = (await getCollection("blog")).sort(
    (a, b) => a.data.date.valueOf() - b.data.date.valueOf()
  );

  return [
    ...pages,
    ...posts.map(
      (post): PageLink => ({
        id: `/blog/${post.id}`,
        href: `/blog/${post.id}/`,
        title: post.data.title,
        excerpt: post.data.description,
        kind: "post"
      })
    )
  ];
}
