import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

IMAGE_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp",
    ".bmp", ".tif", ".tiff"
}


def prepare(archive, out, report, count, seed, expected_md5):
    if count < 1:
        raise ValueError("Count must be positive")

    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")

    with archive.open("rb") as f:
        actual_md5 = hashlib.file_digest(f, "md5").hexdigest()

    if actual_md5 != expected_md5.lower():
        raise ValueError(f"Checksum mismatch: {actual_md5}")

    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive, "r:*") as tar:
        candidates = {}
        seen = set()

        for member in tar:
            p = PurePosixPath(member.name)

            if not member.isfile() or p.suffix.lower() not in IMAGE_EXTS:
                continue

            if p.is_absolute() or ".." in p.parts or "\\" in member.name:
                raise ValueError(f"Unsafe archive path: {member.name}")

            if len(p.parts) > 1 and p.parts[0] == archive.stem:
                p = PurePosixPath(*p.parts[1:])

            name = p.as_posix()

            if name.casefold() in seen:
                raise ValueError(f"Duplicate archive path: {name}")

            seen.add(name.casefold())
            candidates[name] = member

        if len(candidates) < count:
            raise ValueError(
                f"Only {len(candidates)} images available; requested {count}"
            )

        selected = sorted(
            candidates,
            key=lambda n: (
                hashlib.sha256(f"{seed}:{n}".encode()).hexdigest(), n
            )
        )[:count]

        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "images"
            stage.mkdir()

            for name in sorted(
                selected, key=lambda n: candidates[n].offset_data
            ):
                dst = stage / name
                dst.parent.mkdir(parents=True, exist_ok=True)

                with tar.extractfile(candidates[name]) as src, dst.open("xb") as dest:
                    shutil.copyfileobj(src, dest)

            stage.rename(out)

    report.write_text(json.dumps({
        "archive": archive.name,
        "archive_md5": actual_md5,
        "seed": seed,
        "available_images": len(candidates),
        "selected_count": len(selected),
        "selected_paths": selected
    }, indent=2) + "\n")

    print(f"{archive.name}: {len(candidates)} available, {len(selected)} selected")
    print(f"Original images: {out}\nSelection report: {report}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--md5", required=True)

    args = parser.parse_args()

    prepare(
        args.archive,
        args.out,
        args.report,
        args.count,
        args.seed,
        args.md5
    )


if __name__ == "__main__":
    main()
