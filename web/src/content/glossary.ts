// Plain-English definitions used by the inline glossary tooltips and the appendix glossary.

export const GLOSSARY = {
  activation: "The list of numbers a model computes for a piece of text at one layer.",
  layer: "One of the model's 28 processing stages.",
  direction: "An arrow in activation space learned from a good-vs-bad contrast.",
  projection: "How far an input points along a direction.",
  AUROC: "How reliably a score ranks bad above good (0.5 is chance, 1 is perfect).",
  "confidence interval": "The plausible range for the true value.",
  "pre-registration": "Fixing the analysis and decision rules before seeing the data.",
  sham: "A placebo edit of equal strength in an unrelated direction.",
  confound: "Something else that differs between conditions and could explain the result.",
  "standard units": "Differences expressed relative to the signal's typical spread.",
} as const;

export type GlossaryTerm = keyof typeof GLOSSARY;
