"""Rebuild the frozen development images from independently obtained archives."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps

ARCHIVES = {
    'diffusionface_real': ('Real.tar', '72379bcecf6382d7999cce59b33dfcdc'),
    'diffusionface_adm': ('ADM.tar', '8a047a474f411d14309932d04ab14c2d'),
    'diffusionface_ddpm': ('DDPM.tar', '2794d9c22d1294be2f80c65a8397fd3f'),
}


def safe_path(value):
    p = PurePosixPath(value)
    if not p.parts or p.is_absolute() or '..' in p.parts or '\\' in value:
        raise ValueError(f'Unsafe path: {value}')
    return p


def rebuild(package, archives):
    with (package/'rebuild.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['source_dataset'] not in ARCHIVES or r['split'] not in {'train','val','test'} for r in rows):
        raise ValueError('Invalid development recipe')
    for source, (filename, expected_md5) in ARCHIVES.items():
        archive = archives/filename
        with archive.open('rb') as f:
            actual_md5 = hashlib.file_digest(f,'md5').hexdigest()
        if actual_md5 != expected_md5:
            raise ValueError(f'Checksum mismatch: {filename}')
        wanted = {str(safe_path(r['path'])):r for r in rows if r['source_dataset']==source}
        if len(wanted) != sum(r['source_dataset']==source for r in rows):
            raise ValueError(f'Duplicate source paths: {source}')
        found = set()
        with tarfile.open(archive,'r:*') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                path = safe_path(member.name)
                if len(path.parts)>1 and path.parts[0]==archive.stem:
                    path = PurePosixPath(*path.parts[1:])
                name = str(path)
                if name not in wanted:
                    continue
                if name in found:
                    raise ValueError(f'Duplicate archive member: {name}')
                row = wanted[name]
                with tar.extractfile(member) as f:
                    raw = f.read()
                if hashlib.sha256(raw).hexdigest()!=row['file_sha256']:
                    raise ValueError(f'Original mismatch: {name}')
                with Image.open(io.BytesIO(raw)) as im:
                    crop = ImageOps.exif_transpose(im).convert('RGB').crop(tuple(json.loads(row['crop_bbox'])))
                digest = hashlib.sha256(str(crop.size).encode()+crop.tobytes()).hexdigest()
                if digest != row['crop_image_id']:
                    raise ValueError(f'Crop mismatch: {name}')
                rel = safe_path(row['crop_path'])
                if rel.parts[0]!=source:
                    raise ValueError(f'Unexpected crop source: {rel}')
                dest = package/'images'/Path(rel)
                dest.parent.mkdir(parents=True,exist_ok=True)
                crop.save(dest,format='PNG')
                found.add(name)
        if found != set(wanted):
            raise ValueError(f'Missing {len(set(wanted)-found)} archive members: {source}')
        print(f'{source}: {len(found)} exact crops rebuilt and verified',flush=True)
    for split in ('train','val','test'):
        with (package/f'{split}.csv').open(newline='') as f:
            manifest = list(csv.DictReader(f))
        expected = {('images/'+r['crop_path'], '0' if r['source_dataset']=='diffusionface_real' else '1') for r in rows if r['split']==split}
        actual = {(r['image_path'],r['label']) for r in manifest}
        if len(manifest)!=len(expected) or actual!=expected:
            raise ValueError(f'{split} manifest and recipe disagree')
        if not all((package/Path(safe_path(r['image_path']))).is_file() for r in manifest):
            raise ValueError(f'Missing {split} image')
        print(f'{split}: {len(manifest)} images ready',flush=True)
    print('Development dataset rebuild: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--archives',type=Path,required=True)
    args=p.parse_args()
    rebuild(args.package,args.archives)
