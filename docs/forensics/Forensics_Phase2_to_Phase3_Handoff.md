# Phase 2 to Phase 3 — Forensics Handoff

## Current baseline

The frozen DiffusionFace v1 dataset has 11,700 eligible images from 12,000 candidates. Development: 6,846 train, 1,467 validation, 1,467 standard test. Held-out: 960 authentic and 960 LDM images. The audit and repeated assignment passed. Full implementation is on `jp/phase2-data-forensics`, initial commit `86330fa`. See [full notes](JP_Phase2_Forensics_Full_Notes.md) and the aggregate audit JSON in `forensics/reports/phase2/`.

## For ML (Abdullah)

Use the delivered `development/` directory as the dataset root. Each CSV `image_path` is relative to that directory (including the `images/` prefix), `label` is integer 0 real or 1 synthetic, and `generator`, `source_dataset`, and `group_id` supply evaluation metadata. Load RGB PNGs, resize/normalize consistently, fit only on train, use validation for selection, and shuffle training batches only. Do not re-split or tune on either test set. Keep group IDs available for analysis. Report the code revision, model configuration, seed, dataset version and evaluation metrics. Evaluate LDM only after freezing the model and decision threshold. The original/crop dimensions differ; the CNN chooses the input size. Do not infer labels from filenames or source folders.

If authorized data transfer is not available, obtain the three development archives directly from Zenodo and use the frozen development CSVs plus `rebuild.csv`, without independently choosing splits. From `forensics/`:

```bash
python -m detector_data.rebuild_development --package /path/to/development --archives /path/to/archives
```

This verifies archive checksums, selected original hashes and reconstructed crop pixel hashes. It requires the existing recipe and Pillow. It does not reconstruct the held-out bundle. It verifies pixel content rather than requiring byte-identical PNG encoder output.

## For backend (Shawn)

Use the same YuNet model and verified SHA-256, threshold 0.85, NMS 0.3, top-k 5000, largest-face policy, 20% margin, bounded square crop, EXIF orientation and RGB conversion if adopting the baseline's face preprocessing. A no-face or multi-face upload should be explicitly handled rather than silently treated as an ordinary single-face inference. Coordinate any production policy changes with ML/QA and document them. The CNN still controls resizing/normalization. The baseline `crop.py` is an offline batch tool, not yet integrated into the backend request path.

## Reproduce or extend the dataset

Follow `forensics/README.md` for a clean, end-to-end recreation with the official archive checksums, environment, source metadata and crop parameters. The existing working directory on JP's Mac is `~/datasets/diffusionface/`. The finalizer refuses to overwrite an existing handoff; use a fresh dataset workspace for full reproduction or a distinct `--out` for an independent finalizer rerun. Compare canonical manifest SHA-256 against the committed audit. Do not overwrite v1 or generate new splits for a model trained against it.

Important artifacts outside Git:

- `archives/`: original official archives; `raw/`: selected unmodified images.
- `processed/full/`: saved crop images; `manifests/`: intermediate manifests.
- `reports/`: selection reports, crop run summaries, local visual review sheets.
- `handoff_v1/development/`: frozen development bundle (including reconstruction recipe).
- `handoff_v1/heldout/`: held-out evaluation bundle; keep separate.
- `handoff_v1/forensics/`: full master CSV and Parquet, including exclusions, and audit JSON.

Preserve or back up these versioned artifacts in authorized restricted storage. Only the code and aggregate audit/QA data belong in Git by default; the repository alone does not include images or frozen per-image assignments. Obtain the existing frozen metadata from JP as needed, keeping held-out assignments out of model development. Check applicable research and upstream redistribution terms before sharing any image-containing artifact.

## Outstanding work and recommendations

- Verify identity/source lineage metadata before claiming identity-independent evaluation. pHash is not a face-identity tool and can miss transformations or incorrectly group unrelated portraits.
- Retain v1 results; version any change to source selection, margin, threshold, grouping or exclusion policy. Re-run integrity and leakage checks and retrain against any newly frozen development partition.
- Evaluate shortcut learning (color casts, watermarks, source and acquisition patterns) with model errors, original/crop comparisons and external authentic sources. Do not tune on held-out LDM.
- Confirm backend preprocessing and error handling with Shawn. Complete the team shared short CNN run and record an actual false positive/negative when model outputs are available. Do not invent metrics.
- Run persistent tests with `python -m unittest discover -s tests -p 'test_phase2.py' -v` and the inherited smoke test from `forensics/`. Record results and verify the full pipeline on another environment when feasible.
