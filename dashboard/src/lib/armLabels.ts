// Short feature labels per arm in the features-v1 experiment.
// Mirrors experiments/features-v1.yaml; keep in sync when the
// manifest changes.
//
// Shape:
//   label   - one-line "what makes this arm different" caption
//             (shown in tooltips and under sparkline tiles)
//   feature - 2-3 word slug for compact chips
//   isControl - A only (no Jev gate, no feature)

export type ArmLabel = {
  label: string;
  feature: string;
  isControl?: boolean;
};

export const ARM_LABELS: Record<string, ArmLabel> = {
  A: { label: "finBERT control (no Jev gate)", feature: "finBERT only", isControl: true },
  B: { label: "Jev materiality baseline", feature: "Jev baseline" },
  C: { label: "Jev + verdict-feedback loop (M17 lite)", feature: "+ verdict loop" },
  D: { label: "Jev + correlation-aware allocation", feature: "+ corr-aware" },
  E: { label: "Jev + cross-model ensemble (4o-mini + Haiku)", feature: "+ ensemble" },
  F: { label: "Jev + PEAD (post-earnings-drift) handling", feature: "+ PEAD" },
  G: { label: "Jev + regime agent (VIX + yield + Fed + sectors)", feature: "+ regime" },
  H: { label: "Jev + fundamentals + SEC EDGAR RAG (M11)", feature: "+ fundamentals" },
  I: { label: "Jev + social (Grok + Google Trends)", feature: "+ social" },
};

export const armLabel = (arm: string): ArmLabel =>
  ARM_LABELS[arm] ?? { label: `arm ${arm}`, feature: arm };
