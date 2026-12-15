"""Freeze the Phase 2 DiffusionFace baseline and export independent ML bundles."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops, ImageOps

SOURCES = {"real": (6000, "real"), "adm": (2500, "synthetic"),
           "ddpm": (2500, "synthetic"), "ldm": (1000, "synthetic")}
SEED = 1337


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable(key, seed=SEED):
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def pixel_hash(im):
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def read_and_group(root):
    import imagehash
    from .dedup import exact_edges, phash_edges
    from .groups import build_groups

    parts = []
    for name, (count, label) in SOURCES.items():
        df = pd.read_parquet(root / f"manifests/{name}_cropped.parquet")
        require(len(df) == count, f"Unexpected count for {name}")
        require(df.label.eq(label).all(), f"Unexpected label for {name}")
        require(df.source_dataset.eq(f"diffusionface_{name}").all(), f"Unexpected source for {name}")
        if label == "synthetic":
            require(df.generator_id.eq(name).all(), f"Unexpected generator for {name}")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    require(not df.duplicated(["source_dataset", "path"]).any(), "Repeated source path")
    require(df[["image_id", "file_sha256", "phash", "crop_status"]].notna().all().all(), "Missing required metadata")
    require(df.crop_status.isin(["ok", "multiple_faces", "no_face", "error"]).all(), "Unknown crop status")
    require(not df.crop_status.eq("error").any(), "Resolve processing errors before freezing")
    # Canonical metadata URI, not a Markdown-formatted link.
    df["source_uri"] = "https://zenodo.org/records/10865300"
    roots = {f"diffusionface_{n}": root / "raw" / n.upper() if n != "real" else root / "raw/Real" for n in SOURCES}
    crop_ids, crop_hashes = [], []
    for i, row in enumerate(df.itertuples(index=False), 1):
        original = roots[row.source_dataset] / row.path
        require(hashlib.sha256(original.read_bytes()).hexdigest() == row.file_sha256, f"Changed original: {original}")
        with Image.open(original) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        require(pixel_hash(rgb) == row.image_id, f"Original pixel hash mismatch: {original}")
        require(str(imagehash.phash(rgb)) == row.phash, f"Original pHash mismatch: {original}")
        if row.crop_status in {"ok", "multiple_faces"}:
            require(isinstance(row.crop_path, str), f"Missing crop path: {original}")
            crop = root / "processed/full" / row.crop_path
            bounds = json.loads(row.crop_bbox)
            require(len(bounds) == 4 and all(isinstance(v, int) for v in bounds), f"Bad crop bounds: {original}")
            l,t,r,b = bounds
            require(0 <= l < r <= rgb.width and 0 <= t < b <= rgb.height and r-l == b-t, f"Invalid crop bounds: {original}")
            expected = rgb.crop(bounds)
            with Image.open(crop) as im:
                require(im.format == "PNG", f"Non-PNG crop: {crop}")
                actual = im.convert("RGB")
            require(actual.size == expected.size and ImageChops.difference(actual, expected).getbbox() is None, f"Crop integrity failure: {crop}")
            require(row.crop_size == actual.width, f"Crop size metadata mismatch: {crop}")
            crop_ids.append(pixel_hash(actual))
            crop_hashes.append(str(imagehash.phash(actual)))
        else:
            require(pd.isna(row.crop_path), f"Unexpected crop: {original}")
            crop_ids.append(None)
            crop_hashes.append(None)
        if i % 1000 == 0:
            print(f"Verified {i}/{len(df)} originals and available crops", flush=True)
    df["crop_image_id"] = crop_ids
    df["crop_phash"] = crop_hashes
    raw_edges = set(exact_edges(df) + phash_edges(df, max_dist=6))
    valid = df[df.crop_image_id.notna()]
    positions = valid.index.to_list()
    crops = valid[["crop_image_id", "crop_phash"]].rename(columns={"crop_image_id":"image_id", "crop_phash":"phash"}).reset_index(drop=True)
    crop_edges = {(positions[i], positions[j]) for i,j in exact_edges(crops) + phash_edges(crops, max_dist=6)}
    edges = raw_edges | crop_edges
    df = build_groups(df, sorted(edges))
    require(all(df.at[i,"group_id"] == df.at[j,"group_id"] for i,j in edges), "Related images assigned different groups")
    counts = {"raw_matching_pairs":len(raw_edges), "crop_matching_pairs":len(crop_edges), "additional_crop_only_pairs":len(crop_edges-raw_edges), "groups":int(df.group_id.nunique())}
    return df, edges, counts


def freeze(df, seed=SEED):
    df = df.copy()
    df["exclusion_reason"] = ""
    df["split"] = "excluded"
    mixed = set(df.groupby("group_id").label.nunique().loc[lambda x:x>1].index)
    groups_ldm = set(df.loc[df.generator_id.eq("ldm"), "group_id"])
    groups_devfake = set(df.loc[df.generator_id.isin(["adm","ddpm"]), "group_id"])
    cross_gen = groups_ldm & groups_devfake
    df.loc[df.group_id.isin(mixed), "exclusion_reason"] = "mixed_label_similarity_group"
    df.loc[df.exclusion_reason.eq("") & df.group_id.isin(cross_gen), "exclusion_reason"] = "heldout_development_similarity_group"
    flag = df.exclusion_reason.eq("") & ~df.crop_status.eq("ok")
    df.loc[flag,"exclusion_reason"] = "crop_" + df.loc[flag,"crop_status"]
    # Remove identical originals or crops within the remaining population.
    seen_raw, seen_crop = set(), set()
    eligible = df[df.exclusion_reason.eq("")].sort_values(["source_dataset","path"])
    for row in eligible.itertuples():
        if row.image_id in seen_raw or row.crop_image_id in seen_crop:
            df.at[row.Index,"exclusion_reason"] = "exact_duplicate"
        else:
            seen_raw.add(row.image_id)
            seen_crop.add(row.crop_image_id)
    eligible = df[df.exclusion_reason.eq("")]
    require(eligible.crop_image_id.notna().all(), "Eligible image missing crop hash")
    ldm = eligible[eligible.generator_id.eq("ldm")]
    require(len(ldm)>0, "No eligible LDM images")
    df.loc[ldm.index,"split"] = "test_heldout"
    real = eligible[eligible.label.eq("real")]
    real_sizes = real.groupby("group_id").size().to_dict()
    real_order = sorted(real_sizes, key=lambda g: (stable(f"heldout:{g}",seed),g))
    require(len(real)>len(ldm), "Not enough real images for heldout and development")
    total = 0
    reserve = set()
    for g in real_order:
        if abs(total + real_sizes[g] - len(ldm)) > abs(total - len(ldm)):
            break
        reserve.add(g)
        total += real_sizes[g]
    require(total>0, "No heldout real images")
    df.loc[real[real.group_id.isin(reserve)].index,"split"] = "test_heldout"
    # Exact group allocation, independently for real and synthetic, stratifying by
    # dominant synthetic source (ties sorted). Groups are never broken.
    dev = df[df.exclusion_reason.eq("") & df.split.eq("excluded")]
    strata = {}
    for gid, g in dev.groupby("group_id"):
        label = g.label.iloc[0]
        if label == "real":
            stratum = "real"
        else:
            counts = g.generator_id.value_counts().to_dict()
            stratum = sorted(counts, key=lambda n:(-counts[n],n))[0]
        strata.setdefault(stratum, []).append((gid,len(g)))
    for stratum, groups in sorted(strata.items()):
        groups.sort(key=lambda x:(stable(f"dev:{stratum}:{x[0]}",seed),x[0]))
        n = sum(size for _,size in groups)
        used = 0
        assignment = {}
        for gid,size in groups:
            midpoint = (used + size/2)/n
            assignment[gid] = "train" if midpoint < .70 else "val" if midpoint < .85 else "test"
            used += size
        indices = dev[dev.group_id.isin(assignment)].index
        df.loc[indices,"split"] = df.loc[indices,"group_id"].map(assignment)
    return df, {"mixed_label_groups":len(mixed), "heldout_development_groups":len(cross_gen)}


def audit(df, edges=()):
    used = df[df.exclusion_reason.eq("")]
    require(used.split.isin(["train","val","test","test_heldout"]).all(), "Unassigned eligible image")
    require(df.loc[df.exclusion_reason.ne(""),"split"].eq("excluded").all(), "Excluded image assigned")
    require(used.crop_status.eq("ok").all(), "Flagged crop included")
    require(used[["group_id","image_id","file_sha256","crop_image_id","crop_path"]].notna().all().all(), "Missing audit metadata")
    for key in ["group_id","image_id","file_sha256","crop_image_id"]:
        require(used.groupby(key).split.nunique().le(1).all(), f"Split leakage: {key}")
    for key in ["image_id","file_sha256","crop_image_id","crop_path"]:
        require(not used[key].duplicated().any(), f"Repeated eligible {key}")
    for i,j in edges:
        if not df.at[i,"exclusion_reason"] and not df.at[j,"exclusion_reason"]:
            require(df.at[i,"split"] == df.at[j,"split"], "Similarity edge crosses splits")
    require(used.loc[used.generator_id.eq("ldm"),"split"].eq("test_heldout").all(), "LDM leaked into development")
    held = used[used.split.eq("test_heldout") & used.label.eq("synthetic")]
    require(len(held)>0 and held.generator_id.eq("ldm").all(), "Heldout synthetic source invalid")
    for split in ["train","val","test","test_heldout"]:
        part = used[used.split.eq(split)]
        require(set(part.label) == {"real","synthetic"}, f"Missing class in {split}")
        if split != "test_heldout":
            require(set(part.loc[part.label.eq("synthetic"),"generator_id"]) == {"adm","ddpm"}, f"Missing development generator in {split}")
    return used


def export(root, out, df, edges, counts, seed):
    used = audit(df, edges)
    require(not out.exists(), f"Output already exists: {out}; use a new output path")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"handoff"
        stage.mkdir()
        for split in ["train","val","test","test_heldout"]:
            base = stage / ("heldout" if split == "test_heldout" else "development")
            base.mkdir(exist_ok=True)
            part = used[used.split.eq(split)].sort_values(["source_dataset","path"])
            rows=[]
            for row in part.itertuples():
                relative = Path("images") / row.crop_path
                dest = base / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root/"processed/full"/row.crop_path,dest)
                rows.append({"image_path":relative.as_posix(),"label":int(row.label=="synthetic"),"generator":row.generator_id if row.label=="synthetic" else "real","source_dataset":row.source_dataset,"group_id":row.group_id})
            pd.DataFrame(rows).to_csv(base/f"{split}.csv",index=False)
        # A data-free recipe enables teammates to reproduce the exact crops
        # from independently acquired official archives without re-splitting.
        recipe = used[used.split.ne("test_heldout")].sort_values(["source_dataset","path"])
        recipe = recipe[["source_dataset","path","file_sha256","crop_bbox","crop_image_id","crop_path","split"]].copy()
        recipe.to_csv(stage/"development"/"rebuild.csv",index=False)
        report = {**counts,"seed":seed,"phash_max_distance":6,"candidate_images":len(df),"eligible_images":len(used),"excluded_images":len(df)-len(used),"identity_level_leakage_verified":False,"crop_status_by_source":pd.crosstab(df.source_dataset,df.crop_status).to_dict(orient="index"),"exclusions":df.loc[df.exclusion_reason.ne(""),"exclusion_reason"].value_counts().to_dict(),"splits_by_label":pd.crosstab(used.split,used.label).to_dict(orient="index"),"splits_by_source":pd.crosstab(used.split,used.source_dataset).to_dict(orient="index"),"audit":"PASS"}
        report["manifest_sha256"] = hashlib.sha256(used[["source_dataset","path","image_id","crop_image_id","group_id","split"]].sort_values(["source_dataset","path"]).to_csv(index=False).encode()).hexdigest()
        reports = stage/"forensics"
        reports.mkdir()
        df.to_parquet(reports/"master_manifest.parquet",index=False)
        df.to_csv(reports/"master_manifest.csv",index=False)
        (reports/"audit_report.json").write_text(json.dumps(report,indent=2)+"\n")
        for folder, text in [("development", "Use train.csv for fitting and val.csv for model selection. Open test.csv only for final in-family evaluation; do not tune on it. ADM/DDPM are development generators."),("heldout","LDM and separate authentic images. Keep inaccessible during fitting and model selection; evaluate once the model is frozen.")]:
            (stage/folder/"README.md").write_text("# DiffusionFace Phase 2 v1\n\n"+text+"\n\nCSV image_path is relative to this folder. Label 0 = real; 1 = synthetic. Images are lossless RGB PNG crops, variable dimensions; resize/normalize consistently in the ML loader. Do not randomize or recreate splits. Dataset: https://zenodo.org/records/10865300 (research use; verify redistribution terms before transferring images). Exact and pHash groups checked across originals and crops. Identity-level leakage has not been verified.\n")
        stage.rename(out)
    print(json.dumps(report,indent=2),flush=True)
    print(f"Handoff created at {out}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    out=args.out or args.root/"handoff_v1"
    require(not out.exists(), f"Output already exists: {out}")
    df,edges,counts=read_and_group(args.root)
    frozen,extra=freeze(df,args.seed)
    again,_=freeze(df,args.seed)
    require(frozen[["split","exclusion_reason"]].equals(again[["split","exclusion_reason"]]),"Nonreproducible split")
    print("Repeated split assignment: PASS",flush=True)
    export(args.root,out,frozen,edges,{**counts,**extra},args.seed)


if __name__ == "__main__":
    main()
