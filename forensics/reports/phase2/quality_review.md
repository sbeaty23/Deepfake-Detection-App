# Phase 2 visual quality review — December 15, 2026

| Source | Saved crops | Mean side (px) | Median | Max |
|---|---:|---:|---:|---:|
| Real | 5995 | 251.824020 | 256 | 256 |
| ADM | 2497 | 252.098518 | 256 | 256 |
| DDPM | 2497 | 250.937525 | 256 | 256 |
| LDM | 1000 | 252.840000 | 256 | 256 |

All originals: 256 × 256 PNG. Saved crops include flagged multi-face images; these are not eligible for the baseline. Reviewed 12 real and 12 ADM successful pilot pairs; all 22 flagged real images; 12 successful DDPM pairs and all three DDPM failures; and 12 representative development mixed-label pairs. LDM images were not included in the final visual review. No quantitative ground-truth face detection accuracy or identity checks were performed.

Representative successful crops preserve face/context. Background people, unusual makeup, pose, lighting, obstruction and distorted synthetic portraits explain plausible detection failures. Some real images have text/watermarks, and some DDPM images have pronounced color casts; these are possible classification shortcuts. Similar mean crop dimensions and uniform original file format reduce, but do not eliminate, shortcut risks. Mixed-label pHash pairs often appear visibly different; pHash similarity is not proof of duplicate content or wrong labels. Retain the conservative v1 exclusions and report potential selection bias rather than relabeling samples. No changes to the frozen splits were made during this review.

Local review sheets (not distributed in Git): `real_crop_pilot.jpg`, `adm_crop_pilot.jpg`, `real_flagged_review.jpg`, `ddpm_final_review.jpg`, `mixed_final_review.jpg`, under the dataset's `reports/` directory. The master manifest and audit report record image-level exclusions and split counts. These notes are a text-only record of the observed review, not a substitute for the actual private images.
