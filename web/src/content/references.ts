// Related work shown in the "Where this sits" section. Copied from docs/REPORT.md §7
// (identifiers checked there); glosses are one plain-English line each.

export interface Ref {
  cite: string;
  /** omitted when docs/REPORT.md gives no checked identifier */
  href?: string;
  gloss: string;
}

export const METHODS_REFS: Ref[] = [
  {
    cite: "Tigges et al. 2024",
    href: "https://arxiv.org/abs/2310.15154",
    gloss: "Sentiment is represented along a single linear direction in language models.",
  },
  {
    cite: "Marks & Tegmark 2024",
    href: "https://arxiv.org/abs/2310.06824",
    gloss: "Truth and falsehood form simple linear structure that a difference-of-means probe can find.",
  },
  {
    cite: "Turner et al. 2023",
    href: "https://arxiv.org/abs/2308.10248",
    gloss: "Adding a direction to a model's activations steers what it does (activation steering).",
  },
  {
    cite: "Rimsky et al. 2024",
    href: "https://arxiv.org/abs/2312.06681",
    gloss: "Contrastive activation addition: steering vectors built from paired good/bad examples.",
  },
  {
    cite: "Arditi et al. 2024",
    href: "https://arxiv.org/abs/2406.11717",
    gloss: "Removing one direction can switch off a behaviour; the template for my erasing test.",
  },
  {
    cite: "Hewitt & Liang 2019",
    href: "https://aclanthology.org/D19-1275/",
    gloss: "Control tasks: a probe must beat what it could learn from surface features alone.",
  },
];

export const RELATED_REFS: Ref[] = [
  {
    cite: "Han et al. 2026",
    href: "https://arxiv.org/abs/2605.30232",
    gloss: "Reinforcement learning recruits a 'functional welfare axis' inside language models.",
  },
  {
    cite: "Tagliabue, Dung & Berg 2026",
    href: "https://arxiv.org/abs/2609.16247",
    gloss: "A 'pain axis': models represent self-directed harm and act on it.",
  },
  {
    cite: "Berg & Kaiser 2026",
    href: "https://arxiv.org/abs/2609.35591",
    gloss:
      "Hidden valence: holds the visible text fixed and varies only the hidden cache, which is exactly the control my Experiment 2 lacks.",
  },
  {
    cite: "Black & Bloom 2026",
    href: "https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3",
    gloss: "Models are given tools to steer their own states; the closest design to my gated Experiment 4.",
  },
  {
    cite: "Williams 2026",
    href: "https://arxiv.org/abs/2610.36962",
    gloss:
      "Critique: current paradigms don't separate valence from preferences or role-play. This applies to my pilot too: I measure outcome-related readouts, not valence itself.",
  },
];
