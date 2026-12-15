"""Data-free regression tests for the Phase 2 baseline."""
import hashlib
import io
import json
import random
import tarfile
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageChops

from detector_data.crop import process_image, square_crop
from detector_data.dedup import phash_edges
from detector_data.finalize_dataset import audit, freeze
from detector_data.prepare_archive import prepare


def fixture():
    rows = []
    for name, count in [('real', 40), ('adm', 30), ('ddpm', 30), ('ldm', 8)]:
        for i in range(count):
            key = f'{name}-{i:03d}'
            rows.append(dict(source_dataset=f'diffusionface_{name}', path=key+'.png',
                label='real' if name=='real' else 'synthetic', generator_id=None if name=='real' else name,
                group_id=key, image_id='raw-'+key, file_sha256='file-'+key,
                crop_image_id='crop-'+key, crop_path=f'diffusionface_{name}/{key}.png.png', crop_status='ok'))
    df = pd.DataFrame(rows)
    return df


class SplitTests(unittest.TestCase):
    def test_reproducible_and_audited(self):
        df = fixture()
        a, _ = freeze(df)
        b, _ = freeze(df.sample(frac=1, random_state=42))
        pd.testing.assert_frame_equal(a[['split','exclusion_reason']].sort_index(), b[['split','exclusion_reason']].sort_index())
        used = audit(a)
        self.assertEqual(len(used), len(df))
        self.assertEqual(set(used.loc[used.generator_id.eq('ldm'), 'split']), {'test_heldout'})
        self.assertEqual(len(used.query("split == 'test_heldout' and label == 'real'")), 8)

    def test_filter_policy(self):
        df = fixture()
        df.loc[40,'group_id'] = df.loc[0,'group_id']
        df.loc[100,'group_id'] = df.loc[70,'group_id']
        df.loc[1,'crop_status'] = 'no_face'
        df.loc[2,'crop_status'] = 'multiple_faces'
        for col in ['image_id','file_sha256','crop_image_id']:
            df.loc[4,col] = df.loc[3,col]
        result,_ = freeze(df)
        audit(result)
        self.assertEqual(result.loc[[0,40],'exclusion_reason'].tolist(), ['mixed_label_similarity_group']*2)
        self.assertEqual(result.loc[[70,100],'exclusion_reason'].tolist(), ['heldout_development_similarity_group']*2)
        self.assertEqual(result.loc[1,'exclusion_reason'], 'crop_no_face')
        self.assertEqual(result.loc[2,'exclusion_reason'], 'crop_multiple_faces')
        self.assertEqual(result.loc[4,'exclusion_reason'], 'exact_duplicate')

    def test_audit_rejects_contamination(self):
        frozen,_ = freeze(fixture())
        a = frozen.index[frozen.split.eq('train')][0]
        b = frozen.index[frozen.split.eq('val')][0]
        for key in ['group_id','image_id','file_sha256','crop_image_id']:
            contaminated = frozen.copy()
            contaminated.loc[b,key] = contaminated.loc[a,key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f'Split leakage: {key}'):
                audit(contaminated)
        with self.assertRaisesRegex(ValueError,'Similarity edge crosses splits'):
            audit(frozen, [(a,b)])
        contaminated = frozen.copy()
        fake = contaminated.index[contaminated.split.eq('train') & contaminated.label.eq('synthetic')][0]
        contaminated.loc[fake,'generator_id'] = 'ldm'
        with self.assertRaisesRegex(ValueError,'LDM leaked'):
            audit(contaminated)


class HashTests(unittest.TestCase):
    def test_matches_exhaustive(self):
        rng = random.Random(1337)
        hashes = [rng.getrandbits(64) for _ in range(200)]
        hashes.extend([hashes[0], hashes[0]^1, hashes[0]^63, hashes[0]^127])
        df = pd.DataFrame({'phash':[f'{h:016x}' for h in hashes]})
        for threshold in [0,1,6,7]:
            expected = {(i,j) for i,j in combinations(range(len(hashes)),2) if (hashes[i]^hashes[j]).bit_count() <= threshold}
            self.assertEqual(set(phash_edges(df,threshold)), expected)

    def test_invalid_and_oversized_bucket(self):
        with self.assertRaises(ValueError):
            phash_edges(pd.DataFrame({'phash':['bad']}))
        with self.assertRaisesRegex(ValueError,'Oversized'):
            phash_edges(pd.DataFrame({'phash':['0'*16]*4}), max_bucket=3)


class ArchiveTests(unittest.TestCase):
    def test_selection_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'Real.tar'
            payloads = {f'{i}.png': f'fixture-{i}'.encode() for i in range(12)}
            with tarfile.open(archive,'w') as tar:
                for name, data in payloads.items():
                    member = tarfile.TarInfo('Real/'+name)
                    member.size = len(data)
                    tar.addfile(member,io.BytesIO(data))
            digest = hashlib.md5(archive.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'Checksum mismatch'):
                prepare(archive,root/'bad',root/'bad.json',5,1337,'0'*32)
            for dest in ['a','b']:
                prepare(archive,root/dest,root/f'{dest}.json',5,1337,digest)
            paths = json.loads((root/'a.json').read_text())['selected_paths']
            self.assertEqual(paths,json.loads((root/'b.json').read_text())['selected_paths'])
            self.assertEqual(len(paths),5)
            for name in paths:
                self.assertEqual((root/'a'/name).read_bytes(),payloads[name])
            with self.assertRaises(FileExistsError):
                prepare(archive,root/'a',root/'a.json',5,1337,digest)

    def test_unsafe_archive_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            archive=root/'unsafe.tar'
            with tarfile.open(archive,'w') as tar:
                member=tarfile.TarInfo('../escape.png')
                member.size=1
                tar.addfile(member,io.BytesIO(b'x'))
            with self.assertRaisesRegex(ValueError,'Unsafe archive path'):
                prepare(archive,root/'out',root/'report.json',1,1337,hashlib.md5(archive.read_bytes()).hexdigest())
            self.assertFalse((root/'out').exists())


class CropTests(unittest.TestCase):
    def test_square_boundary(self):
        self.assertEqual(square_crop([10,10,20,20],100,100,0.2),(6,6,34,34))
        self.assertEqual(square_crop([0,0,60,60],100,80,0.2),(0,0,80,80))
        with self.assertRaises(ValueError):
            square_crop([0,0,0,10],100,100,0.2)

    def test_crop_integrity_and_failure_status(self):
        class Detector:
            def __init__(self,faces): self.faces=faces
            def setInputSize(self,size): self.size=size
            def detect(self,image): return 1,self.faces
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=root/'raw.png'
            im=Image.fromarray(np.random.default_rng(1337).integers(0,256,(100,100,3),dtype=np.uint8))
            im.save(raw)
            digest=hashlib.sha256(raw.read_bytes()).hexdigest()
            small=np.zeros(15,dtype=np.float32); small[:4]=[5,5,10,10]; small[14]=0.95
            large=np.zeros(15,dtype=np.float32); large[:4]=[20,20,40,40]; large[14]=0.9
            for faces,status in [(None,'no_face'),(np.array([large]),'ok'),(np.array([small,large]),'multiple_faces')]:
                out=root/f'{status}.png'
                record=process_image(Detector(faces),raw,out,0.2)
                self.assertEqual(record['crop_status'],status)
                if status=='no_face': self.assertFalse(out.exists())
                else:
                    self.assertEqual(json.loads(record['face_bbox']),[20,20,40,40])
                    expected=im.crop(tuple(json.loads(record['crop_bbox'])))
                    with Image.open(out) as actual:
                        self.assertIsNone(ImageChops.difference(expected,actual.convert('RGB')).getbbox())
            self.assertEqual(hashlib.sha256(raw.read_bytes()).hexdigest(),digest)


if __name__ == '__main__':
    unittest.main()
