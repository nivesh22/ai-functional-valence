// Author and link details for the portfolio site. Every personal field lives here.
// Empty strings are hidden on the page (nothing is rendered for them).

export interface SiteInfo {
  /** Author name; when empty the page says "the author". */
  name: string;
  /** One-paragraph bio; hidden when empty. */
  bio: string;
  github: string;
  linkedin: string;
  repoUrl: string;
  reportUrl: string;
}

export const site: SiteInfo = {
  name: "Nivesh Kannan Elangovanraaj",
  bio:
    "Nivesh is an analytics professional with eight years of industry experience across healthcare, financial services, and e-commerce, currently pursuing a Master’s in Business Analytics at UCLA Anderson School of Management. His interests lie at the intersection of artificial intelligence, statistical modeling, and business strategy, with a focus on translating complex data into actionable insights and measurable business impact.",
  github: "https://github.com/nivesh22",
  linkedin: "https://www.linkedin.com/in/nivesh-elangovanraaj/",
  repoUrl: "https://github.com/nivesh22/ai-functional-valence",
  reportUrl: "https://github.com/nivesh22/ai-functional-valence/blob/main/docs/REPORT.md",
};

export const authorName = (s: SiteInfo = site): string => s.name.trim() || "the author";

/** Links that have a URL, in display order. */
export function siteLinks(s: SiteInfo = site): { label: string; href: string }[] {
  return (
    [
      ["GitHub", s.github],
      ["LinkedIn", s.linkedin],
      ["Code repository", s.repoUrl],
      ["Technical report", s.reportUrl],
    ] as const
  )
    .filter(([, href]) => href.trim() !== "")
    .map(([label, href]) => ({ label, href }));
}
