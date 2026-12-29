import type { ForensicsReport, LikelihoodBand } from "../types/forensics";

const DEFAULT_BASE_URL = "http://127.0.0.1:8000";

const VALID_BANDS: LikelihoodBand[] = [
  "low",
  "moderate",
  "elevated",
  "inconclusive",
];

function normalizeBand(raw: unknown): LikelihoodBand {
  if (typeof raw === "string" && VALID_BANDS.includes(raw as LikelihoodBand)) {
    return raw as LikelihoodBand;
  }
  return "inconclusive";
}

function toStringArray(raw: unknown, fallback: string[]): string[] {
  if (Array.isArray(raw)) {
    return raw.filter((item): item is string => typeof item === "string");
  }
  return fallback;
}

export async function analyzeImageWithBackend(
  file: File,
  baseUrl = (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
    DEFAULT_BASE_URL
): Promise<ForensicsReport> {
  const formData = new FormData();
  formData.append("image", file);

  const normalizedBase = baseUrl.replace(/\/+$/, "");
  const response = await fetch(`${normalizedBase}/api/analyze`, {
    method: "POST",
    body: formData,
  });

  const payload = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail =
      typeof payload?.detail === "string"
        ? payload.detail
        : `Analysis failed (HTTP ${response.status}).`;
    throw new Error(detail);
  }

  return {
    id: typeof payload?.id === "string" ? payload.id : `run-${Date.now()}`,
    source: "backend",
    likelihoodBand: normalizeBand(payload?.likelihoodBand ?? payload?.band),
    headline:
      typeof payload?.headline === "string"
        ? payload.headline
        : typeof payload?.message === "string"
          ? payload.message
          : "Backend analysis complete",
    summary:
      typeof payload?.summary === "string"
        ? payload.summary
        : typeof payload?.message === "string"
          ? payload.message
          : "Structured summary not provided by backend.",
    signals: Array.isArray(payload?.signals) ? payload.signals : [],
    metadataNotes: toStringArray(payload?.metadataNotes, []),
    provenanceNotes: toStringArray(payload?.provenanceNotes, []),
    certaintyLimits: toStringArray(payload?.certaintyLimits, [
      "Model outputs are probabilistic and should be corroborated.",
    ]),
    nextSteps: toStringArray(payload?.nextSteps, []),
    analyzedAt:
      typeof payload?.analyzedAt === "string"
        ? payload.analyzedAt
        : new Date().toISOString(),
  };
}