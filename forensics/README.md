# Data and forensics — DiffusionFace Phase 2

The Phase 2 baseline uses a dedicated workflow to freeze a binary portrait dataset. The legacy `detector_data.cli` ingestion/group/split/audit commands remain available for exploratory work, but **`finalize_dataset` is the authority for the v1 baseline**. The generic split configuration is not the frozen DiffusionFace configuration.

- [Phase 2 full notes](../docs/forensics/JP_Phase2_Forensics_Full_Notes.md)
- [Phase 3 handoff](../docs/forensics/Forensics_Phase2_to_Phase3_Handoff.md)
- [Recorded aggregate audit](reports/phase2/audit_report.json)

## Setup

Run from the repository's `forensics/` directory. Tested environment: Python 3.14.0, macOS Apple Silicon. Use the lock file to reproduce the known working environment; other platforms/Python versions may need compatible dependency versions and independent validation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
PYTHONPATH=. python tests/smoke_test.py
python -m unittest discover -s tests -p 'test_phase2.py' -v
```

## Reproduce v1 from official archives

Use a **new workspace**; the commands below are for a clean reconstruction, not for overwriting JP's existing dataset. Keep data outside Git. Allow room for archives (about 12 GB), selected images, crops and handoff copies. Acquire `Real.tar`, `ADM.tar`, `DDPM.tar`, `LDM.tar` from https://zenodo.org/records/10865300 under applicable research and upstream terms. Save them to `$DATA/archives`.

```bash
export DATA="$HOME/datasets/diffusionface_reproduction"
mkdir -p "$DATA"/{archives,raw,processed,manifests,reports,models}
```

Download the model separately and verify its hash before using it:

```bash
curl -fL --retry 3 -o "$DATA/models/face_detection_yunet_2023mar.onnx" \
  https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx
shasum -a 256 "$DATA/models/face_detection_yunet_2023mar.onnx"
```

Expected SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. Stop if it does not match.

Once all four archives are present, use this orchestration block from the activated environment. It generates local YAML configs and invokes the same modules used for the recorded baseline. It intentionally fails on an existing extraction/handoff; use a fresh workspace.

```bash
python - <<'PY'
import os
import subprocess
import sys
from pathlib import Path
import yaml

root = Path(os.environ['DATA'])
sources = [
    ('Real', 6000, '72379bcecf6382d7999cce59b33dfcdc', None),
    ('ADM', 2500, '8a047a474f411d14309932d04ab14c2d', 'pixel_diffusion'),
    ('DDPM', 2500, '2794d9c22d1294be2f80c65a8397fd3f', 'pixel_diffusion'),
    ('LDM', 1000, 'e1281fa77c54404c8081aaadb55190c7', 'latent_diffusion'),
]
def run(module, *args):
    subprocess.run([sys.executable, '-m', module, *map(str, args)], check=True)

for folder, count, md5, family in sources:
    name = folder.lower()
    raw = root / 'raw' / folder
    config = root / f'sources_{name}.yaml'
    manifest = root / 'manifests' / f'{name}_manifest.parquet'
    fields = dict(label='real' if family is None else 'synthetic',
                  label_confidence='dataset_provided',
                  source_uri='https://zenodo.org/records/10865300',
                  commercial_train_ok=False)
    if family is not None:
        fields.update(generator_id=name, generator_family=family, gen_method='unconditional')
    config.write_text(yaml.safe_dump({'sources': [{'name': f'diffusionface_{name}', 'root': str(raw), 'fields': fields}]}))
    run('detector_data.prepare_archive', '--archive', root/'archives'/f'{folder}.tar',
        '--out', raw, '--report', root/'reports'/f'{name}_selection.json',
        '--count', count, '--seed', 1337, '--md5', md5)
    run('detector_data.cli', 'ingest', '--sources', config, '--out', manifest, '--workers', 4)
    run('detector_data.crop', '--manifest', manifest, '--sources', config,
        '--model', root/'models'/'face_detection_yunet_2023mar.onnx',
        '--out', root/'processed'/'full',
        '--output-manifest', root/'manifests'/f'{name}_cropped.parquet',
        '--report', root/'reports'/f'{name}_crop_full.json',
        '--threshold', 0.85, '--margin', 0.20, '--seed', 1337)
run('detector_data.finalize_dataset', '--root', root, '--seed', 1337)
PY
```

The finalizer checks originals/crops, computes exact and pHash groups, excludes ambiguous/flagged samples, allocates deterministic group-level splits, audits leakage, and writes `handoff_v1/`. Compare the new report with the committed report, especially the canonical manifest hash:

```bash
cat "$DATA/handoff_v1/forensics/audit_report.json"
```

Expected v1 digest: `b4cf010e42ee9b5807110858c6a76a4f3bf2216cc83a7d9c8c6f366f29de8d46`. A differing digest is not a successful reproduction; investigate version, detector or input differences and preserve the original v1. Full clean reconstruction on a second machine is not yet verified.

## Outputs

`development/` has `images/`, `train.csv` (6846), `val.csv` (1467), `test.csv` (1467), `rebuild.csv`, and README. `heldout/` has its own `images/`, `test_heldout.csv` (1920) and README. `forensics/` has a 12,000-row master manifest and aggregate audit report. Label 0 is real and 1 synthetic. Image paths are relative to each bundle. Do not resplit, expose held-out data during development or commit restricted images. Identity-level leakage is unverified.

For the original generic pipeline, `configs/sources.yaml` and `configs/splits.yaml` are examples and must be adapted to actual data. Optional embedding tools require additional dependencies and threshold validation; they were not part of v1.
