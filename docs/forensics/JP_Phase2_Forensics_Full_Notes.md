# Phase 2 — Data and Forensics: Full Notes

**Owner:** James (JP) DiGuiseppe  
**Baseline:** DiffusionFace v1, December 14–15, 2026  
**Implementation commit:** `86330fa` (`jp/phase2-data-forensics`)

## 1. Purpose and scope

The data/forensics role prepares a reproducible, quality-checked image dataset for the custom CNN. The initial task is binary classification of authentic versus fully synthetic portraits, not video deepfake detection or identification of every kind of manipulation. Abdullah owns model architecture, training and evaluation; Shawn owns backend integration; Pat owns frontend/QA. No CNN performance is claimed in these notes.

The inherited pipeline already supported image ingestion, hashing, grouping and splitting. Its 162-image artificial smoke test passed before and after the Phase 2 changes. The original source configuration was a placeholder and the pipeline lacked a saved face-crop stage and comprehensive baseline-specific auditing. Phase 2 retains the useful inherited components and adds a dedicated finalizer rather than treating the legacy generic split/audit CLI as the v1 authority.

## 2. Dataset acquisition and provenance

Official dataset: [DiffusionFace](https://github.com/Rapisurazurite/DiffFace), [Zenodo record 10865300](https://zenodo.org/records/10865300). The real portraits are from the dataset's authentic source; the ADM (P2/ADM-derived), DDPM and LDM archives represent unconditional synthetic generation. Source labels are dataset-provided, not independently authenticated for every image. LDM is reserved for unseen-generator evaluation. This tests generalization to one withheld source within diffusion generation, not to every possible generator family.

| Archive | Candidate images | Published MD5 |
|---|---:|---|
| Real.tar | 6,000 | `72379bcecf6382d7999cce59b33dfcdc` |
| ADM.tar | 2,500 | `8a047a474f411d14309932d04ab14c2d` |
| DDPM.tar | 2,500 | `2794d9c22d1294be2f80c65a8397fd3f` |
| LDM.tar | 1,000 | `e1281fa77c54404c8081aaadb55190c7` |

`prepare_archive.py` verifies the archive MD5, accepts regular image members, checks unsafe paths and duplicate filenames, ranks candidate paths by SHA-256 of the seed and relative name, and extracts a fixed number of original byte streams. Seed 1337 makes selection deterministic for the same archive and path layout. Selection reports record the checksum, candidate count and chosen filenames. Real.tar contained 30,000 images; the 6,000 selected real files occupied 668 MB. Original files and archive downloads live outside Git.

DiffusionFace is intended for research; upstream image terms may constrain redistribution. The Zenodo license should not be interpreted as overriding upstream rights. Keep photographs, generated review sheets and held-out assignments private, and verify applicable terms before transferring data. The development rebuild utility permits independently acquired official archives to be used with the frozen crop recipe.

## 3. Ingestion and manifest

`ingest.py` recursively reads supported images with Pillow, applies EXIF orientation and converts to RGB. It records the whole-file SHA-256, decoded RGB SHA-256 (including dimensions), pHash, dimensions, format, source and label metadata. The manifest is a Parquet table rather than a folder-based split. Optional sidecars can supply per-image metadata when verified.

All 12,000 selected files were ingested successfully as 256 × 256 PNGs, with no missing pHashes. The original real subset had 5,999 unique file/pixel hashes: `7384.png` and `7385.png` were byte-identical. Each synthetic subset had unique hashes within its source. Cross-source checks were still necessary.

## 4. Face localization and cropping

`crop.py` uses the pretrained OpenCV YuNet 2023mar model via `FaceDetectorYN`. Model SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. Tested OpenCV version: 4.13.0 (package `opencv-python-headless==4.13.0.92`). Parameters: detection threshold 0.85, NMS 0.3, top-k 5000, margin 0.20, seed 1337 for pilot sampling.

YuNet returns boxes, landmarks and confidence. Select the largest box (confidence breaks area ties), center a square using the longer box dimension with 20% margin on each side, cap the square to image dimensions and shift it within the frame. Preserve original RGB pixels inside the crop; save as lossless PNG without resizing, sharpening or color adjustment. Multiple faces receive a primary crop and a review flag; no-face samples receive no crop. Both are excluded from the baseline. Original files are not deleted or rewritten. A cropped filename can end in `.png.png` intentionally because the original filename is retained and a new PNG suffix is appended.

| Source | Candidate | Single face | Multiple faces | No face | Errors | Mean saved crop side |
|---|---:|---:|---:|---:|---:|---:|
| Real | 6000 | 5978 | 17 | 5 | 0 | 251.824 px |
| ADM | 2500 | 2497 | 0 | 3 | 0 | 252.099 px |
| DDPM | 2500 | 2497 | 0 | 3 | 0 | 250.938 px |
| LDM | 1000 | 1000 | 0 | 0 | 0 | 252.840 px |
| Total | 12000 | 11972 | 17 | 11 | 0 | — |

Single-face detection success was 99.77%; this is an operational acceptance rate, not measured face-detector accuracy against annotated bounding boxes. Both the 100-image real pilot and the 100-image ADM pilot reported 100 successful single-face detections. The real pilot also verified original SHA-256 and pixel equality of each crop. Seventy of those 100 crops retained full dimensions; these portraits were already tightly framed.

The finalizer verified all 12,000 original file hashes, decoded pixel hashes and pHashes, and verified expected RGB pixels, dimensions and crop boundaries for all 11,989 saved crops (including the 17 multi-face crops).

## 5. Duplicate and similarity grouping

Exact SHA-256 equality identifies identical file content or decoded images. A 64-bit perceptual hash summarizes coarse image structure; Hamming distance counts differing hash bits. `dedup.py` uses banded candidate lookup and a distance threshold of six bits. At least one band matches for a pair within the threshold. The updated code stores matched edges rather than every compared pair, validates hash values and raises an error rather than silently skipping oversized buckets. Exhaustive comparisons on a synthetic fixture matched the optimized results at thresholds 0, 1, 6 and 7.

`finalize_dataset.py` unions original and crop matching edges, then invokes inherited connected-component grouping. A group can contain indirectly linked images; not all members are necessarily pairwise similar. The existing grouping logic also supports provenance and identity metadata where populated. A stable group ID is derived from a representative image hash. Grouping runs before exclusions to preserve connections through flagged images.

| Result | Count |
|---|---:|
| Preliminary real + ADM candidates | 8500 |
| Preliminary groups | 8372 |
| Preliminary mixed-label groups | 35 |
| Full original matching edges | 217 |
| Full crop matching edges | 202 |
| Additional crop-only edges | 49 |
| Full groups | 11744 |
| Mixed-label groups | 82 |
| Groups touching LDM and development synthetic sources | 23 |

These are matching-edge/group counts, not counts of confirmed duplicate photographs. The mixed-label review of 12 representative development pairs showed that low pHash distances can occur for visibly different portraits. No label was changed solely on pHash evidence. Ambiguous cross-label and cross-generator groups were excluded conservatively; false-positive exclusions and selection bias are possible.

## 6. Frozen splits and exclusions

The v1 finalizer excludes entire mixed-label groups, then remaining groups bridging LDM and development synthetic sources, then flagged crops, then redundant exact originals/crops. The exclusion reason is mutually exclusive according to this priority. Real groups are reserved to pair with eligible LDM images; the remaining groups are deterministically ordered by seeded hash and assigned to development splits, stratified by real vs dominant synthetic generator. Group membership is never broken. The requested 70/15/15 allocation was achieved exactly in total development counts.

| Exclusion reason | Images |
|---|---:|
| Mixed-label similarity group | 245 |
| Held-out/development similarity group | 26 |
| Multiple faces | 17 |
| No face | 11 |
| Redundant exact duplicate | 1 |
| Total | 300 |

| Split | Real | ADM | DDPM | LDM | Total |
|---|---:|---:|---:|---:|---:|
| Train | 3420 | 1707 | 1719 | 0 | 6846 |
| Validation | 733 | 365 | 369 | 0 | 1467 |
| Standard test | 733 | 366 | 368 | 0 | 1467 |
| Held-out test | 960 | 0 | 0 | 960 | 1920 |
| Total | 5846 | 2438 | 2456 | 960 | 11700 |

The finalizer verified unique eligible exact image hashes, file hashes and crop hashes, checked group membership and similarity edges across all four splits, checked held-out isolation and both-class/source coverage. Repeating split assignment produced identical assignments and exclusions. Image-level audit passed. Frozen manifest digest: `b4cf010e42ee9b5807110858c6a76a4f3bf2216cc83a7d9c8c6f366f29de8d46` (SHA-256 of canonical selected columns, not the physical Parquet file). See `forensics/reports/phase2/audit_report.json` for the recorded run.

## 7. Visual QA and shortcut risks

Reviewed 12 real and 12 ADM successful pilot crop pairs, the 22 flagged real samples, 12 DDPM successful crop pairs and three DDPM failures, plus 12 mixed-label similarity pairs. Real multiple-face flags often included background people; undetected faces included unusual makeup, pose or lighting. DDPM failures showed heavy color distortion/lighting or obstruction. Representative successful crops retained the primary face and surrounding context. The contact sheets are stored locally in `~/datasets/diffusionface/reports/` and were not added to Git.

All original images share resolution and format, and mean crop sides were similar by source. This reduces simple size/format shortcuts but does not eliminate them. Real images can contain text/watermarks and DDPM images sometimes show distinctive yellow/green casts. Dataset source, compression history, background, acquisition and generator signatures remain possible confounders. Cropping may remove genuine forensic evidence, and exclusion policies can shift the distribution. Later experiments should compare performance on original vs cropped inputs, report per-generator errors, and test external sources without tuning on frozen test data.

## 8. Handoff and limitations

The development bundle contains 9,780 RGB PNG crops, train/val/test CSVs, a rebuild recipe and usage README. Each CSV records relative image path, label (0 real/1 synthetic), generator, source and group ID. The separately stored held-out bundle contains 1,920 images. JP retains the held-out data until the model and evaluation protocol are frozen. The full 12,000-row forensic manifest retains exclusion reasons and metadata; the 11,700 eligible rows are exported. Abdullah received the development bundle through private Google Drive sharing; receipt/use and applicable redistribution permissions should be confirmed by the team.

**Identity-level leakage is not verified.** Different photographs of the same person, generator memorization, or transformed related images not captured by pHash could cross partitions. Verified identity metadata and validated identity-grouping would require a future experiment and newly versioned splits; do not silently modify v1. No identity-level, fairness, robustness, or CNN accuracy claims follow from these checks.

The environment was Python 3.14.0 on Apple Silicon macOS, captured in `forensics/requirements-lock.txt`; compatibility on other environments and a complete independent reconstruction have not yet been established. The original smoke test passed after implementation and before commit. Persistent regression tests accompany this handoff; record their actual execution results separately. Backend alignment with Shawn and the shared CNN exercise remain to be completed at the time of these notes. The Phase 2-to-Phase 3 handoff document gives practical reproduction and integration instructions.
