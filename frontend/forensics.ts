export type LikelihoodBand =
  | "low"
  | "moderate"
  | "elevated"
  | "inconclusive";

export type ViewState =
  | "idle"
  | "selected"
  | "analyzing"
  | "report"
  | "error";

export interface ForensicSignal {
  id: string;
  category: "frequency" | "lighting" | "edges" | "metadata" | "texture";
  label: string;
  summary: string;
  weight: "low" | "medium" | "high";
}

export interface ForensicsReport {
  id: string;
  source: "backend" | "mock";
  likelihoodBand: LikelihoodBand;
  headline: string;
  summary: string;
  signals: ForensicSignal[];
  metadataNotes: string[];
  provenanceNotes: string[];
  certaintyLimits: string[];
  nextSteps: string[];
  analyzedAt: string;
}