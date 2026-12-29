import type { ForensicsReport, LikelihoodBand } from "../types/forensics";

const BAND_TEMPLATES: Record<
  LikelihoodBand,
  Omit<ForensicsReport, "id" | "source" | "analyzedAt">
> = {
  low: {
    likelihoodBand: "low",
    headline: "Low likelihood of synthetic generation (mock preview)",
    summary:
      "Placeholder signals align more closely with typical camera capture than generative artifacts, though no single check proves authenticity.",
    signals: [
      {
        id: "sig-noise",
        category: "frequency",
        label: "Sensor noise consistency",
        summary: "High-frequency grain distribution appears fairly uniform across the frame.",
        weight: "medium",
      },
      {
        id: "sig-shadows",
        category: "lighting",
        label: "Shadow direction",
        summary: "Primary highlights and contact shadows agree on a single light source.",
        weight: "low",
      },
    ],
    metadataNotes: [
      "EXIF/C2PA fields were not inspected in mock mode; re-uploads or messaging apps often strip headers.",
    ],
    provenanceNotes: [
      "No cryptographic content credentials verified.",
    ],
    certaintyLimits: [
      "Mock fixture only—not produced by a trained detector.",
      "Heavy compression, cropping, or filters can mask both edits and real capture traits.",
    ],
    nextSteps: [
      "Compare against the original uncropped camera file if available.",
      "Verify the posting account or original publication context.",
    ],
  },
  moderate: {
    likelihoodBand: "moderate",
    headline: "Moderate / mixed signals (mock preview)",
    summary:
      "Some localized smoothing or tonal shifts appear alongside natural-looking regions. Treat as a cue for closer review rather than proof.",
    signals: [
      {
        id: "sig-skin",
        category: "texture",
        label: "Micro-texture variance",
        summary: "Fine pore/fabric detail drops off faster around high-contrast boundaries.",
        weight: "medium",
      },
    ],
    metadataNotes: [
      "Metadata inspection skipped in mock mode.",
    ],
    provenanceNotes: [
      "Chain of custody unknown.",
    ],
    certaintyLimits: [
      "Beauty filters, portrait bokeh, and social media resizing can mimic moderate anomalies.",
    ],
    nextSteps: [
      "Inspect unedited crops of hairlines, hands, text, and reflections.",
      "Run backend model inference once endpoint schema is confirmed.",
    ],
  },
  elevated: {
    likelihoodBand: "elevated",
    headline: "Elevated synthetic-artifact indicators (mock preview)",
    summary:
      "Placeholder checks flagged multiple patterns commonly seen in generated or heavily composited images.",
    signals: [
      {
        id: "sig-edge",
        category: "edges",
        label: "Boundary blending",
        summary: "Subtle haloing and inconsistent sharpness along foreground contours.",
        weight: "high",
      },
      {
        id: "sig-spec",
        category: "lighting",
        label: "Specular mismatch",
        summary: "Eye or glass reflections do not match surrounding scene geometry.",
        weight: "medium",
      },
    ],
    metadataNotes: [
      "No embedded provenance manifest detected in mock mode.",
    ],
    provenanceNotes: [
      "Treat external claims of 'raw photo' with skepticism until corroborated.",
    ],
    certaintyLimits: [
      "Placeholder scores cannot distinguish full text-to-image synthesis from targeted inpainting.",
    ],
    nextSteps: [
      "Check reverse-image matches for earlier versions of the scene.",
      "Flag for human forensic review before publishing or relying on the image.",
    ],
  },
  inconclusive: {
    likelihoodBand: "inconclusive",
    headline: "Inconclusive analysis (mock preview)",
    summary:
      "Resolution, compression, or missing signal coverage prevents assigning a reliable likelihood band.",
    signals: [
      {
        id: "sig-meta",
        category: "metadata",
        label: "Insufficient signal coverage",
        summary: "Downsampled pixels limit reliable frequency and edge estimation.",
        weight: "low",
      },
    ],
    metadataNotes: [
      "File may have undergone multiple re-encodes.",
    ],
    provenanceNotes: [
      "No verifiable provenance chain present.",
    ],
    certaintyLimits: [
      "Do not interpret inconclusive output as either real or AI-generated.",
    ],
    nextSteps: [
      "Request a higher-resolution or original file if available.",
      "Rely on independent reporting or primary witnesses.",
    ],
  },
};

export function createMockReport(
  band: LikelihoodBand = "moderate",
  fileName?: string
): ForensicsReport {
  const base = BAND_TEMPLATES[band];
  return {
    ...base,
    id: `mock-${band}-${Date.now()}`,
    source: "mock",
    analyzedAt: new Date().toISOString(),
    metadataNotes: fileName
      ? [`Mock target: ${fileName}`, ...base.metadataNotes]
      : base.metadataNotes,
  };
}