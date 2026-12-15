import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps


def square_crop(box, width, height, margin):
    x, y, w, h = map(float, box[:4])

    if w <= 0 or h <= 0:
        raise ValueError("Invalid face bounding box")

    side = min(
        math.ceil(max(w, h) * (1 + 2 * margin)),
        width,
        height
    )

    cx = x + w / 2
    cy = y + h / 2

    left = max(0, min(round(cx - side / 2), width - side))
    top = max(0, min(round(cy - side / 2), height - side))

    return left, top, left + side, top + side


def process_image(detector, path, destination, margin):
    result = {
        "face_count": None,
        "face_score": None,
        "face_bbox": None,
        "crop_bbox": None,
        "crop_path": None,
        "crop_size": None,
        "crop_status": "error",
        "crop_error": None
    }

    try:
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")

        width, height = image.size
        bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)

        if faces is None or len(faces) == 0:
            result["face_count"] = 0
            result["crop_status"] = "no_face"
            return result

        result["face_count"] = len(faces)

        primary = max(
            faces,
            key=lambda f: (float(f[2] * f[3]), float(f[14]))
        )

        result["face_score"] = float(primary[14])
        result["face_bbox"] = json.dumps(
            [float(v) for v in primary[:4]]
        )

        bounds = square_crop(primary, width, height, margin)
        cropped = image.crop(bounds)

        destination.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(destination, format="PNG")

        result["crop_bbox"] = json.dumps(list(bounds))
        result["crop_size"] = cropped.width
        result["crop_status"] = (
            "ok" if len(faces) == 1 else "multiple_faces"
        )

    except Exception as exc:
        result["crop_error"] = str(exc)

    return result


def run(args):
    config = yaml.safe_load(args.sources.read_text())

    roots = {
        source["name"]: Path(source["root"])
        for source in config["sources"]
    }

    df = pd.read_parquet(args.manifest)

    if args.limit:
        order = sorted(
            range(len(df)),
            key=lambda i: hashlib.sha256(
                (
                    f"{args.seed}:"
                    f"{df.iloc[i]['source_dataset']}:"
                    f"{df.iloc[i]['path']}"
                ).encode()
            ).hexdigest()
        )
        df = df.iloc[order[:args.limit]].copy()

    if not len(df):
        raise ValueError("Empty input manifest")

    detector = cv2.FaceDetectorYN.create(
        str(args.model),
        "",
        (320, 320),
        args.threshold,
        0.3,
        5000
    )

    model_hash = hashlib.sha256(
        args.model.read_bytes()
    ).hexdigest()

    results = []

    for index, row in enumerate(df.itertuples(index=False), 1):
        source = roots[row.source_dataset] / row.path

        relative = (
            Path(row.source_dataset) /
            (row.path + ".png")
        )

        destination = args.out / relative

        record = process_image(
            detector, source, destination, args.margin
        )

        if record["crop_status"] in {"ok", "multiple_faces"}:
            record["crop_path"] = relative.as_posix()

        record["crop_version"] = "yunet-v1"
        results.append(record)

        if index % 100 == 0 or index == len(df):
            print(f"Processed {index}/{len(df)} images")

    output = pd.concat(
        [
            df.reset_index(drop=True),
            pd.DataFrame(results)
        ],
        axis=1
    )

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output_manifest, index=False)

    counts = output["crop_status"].value_counts().to_dict()

    report = {
        "images_processed": len(output),
        "model_sha256": model_hash,
        "opencv_version": cv2.__version__,
        "threshold": args.threshold,
        "margin": args.margin,
        "seed": args.seed,
        "limit": args.limit,
        "status_counts": counts
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--margin", type=float, default=0.20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=1337)

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1")

    if args.margin < 0:
        parser.error("Margin must be nonnegative")

    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")

    run(args)


if __name__ == "__main__":
    main()
