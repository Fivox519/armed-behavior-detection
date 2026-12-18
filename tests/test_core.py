"""不依赖 GPU/权重的单元测试：python -m unittest discover tests"""
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

NAMES = {0: 'axe', 1: 'bottle', 2: 'hammer', 3: 'knife', 4: 'none',
         5: 'steel_pipe', 6: 'stick', 7: 'toy_stick'}  # 与 weights/cls_best.pt 一致


class _T:
    def __init__(self, a): self.a = np.asarray(a, dtype=np.float32)
    def cpu(self): return self
    def numpy(self): return self.a


class FakeYOLO:
    next_probs = None

    def __init__(self, path):
        self.names = NAMES

    def __call__(self, img, verbose=False):
        r = types.SimpleNamespace(probs=types.SimpleNamespace(data=_T(FakeYOLO.next_probs)))
        return [r]


sys.modules.setdefault('ultralytics', types.SimpleNamespace(YOLO=FakeYOLO))
import predict  # noqa: E402
predict.YOLO = FakeYOLO


def probs(**kw):
    p = np.zeros(len(NAMES), dtype=np.float32)
    for k, v in kw.items():
        p[[i for i, n in NAMES.items() if n == k][0]] = v
    return p


class ClassifyTest(unittest.TestCase):
    def setUp(self):
        self.det = predict.ArmedPersonDetectorV2('pose.pt', 'cls.pt')
        self.img = np.zeros((224, 224, 3), np.uint8)

    def run_with(self, p):
        FakeYOLO.next_probs = p
        return self.det._classify_weapon(self.img)

    def test_axe_named_axe(self):
        r = self.run_with(probs(axe=0.9, none=0.05))
        self.assertTrue(r['is_weapon'])
        self.assertEqual(r['class'], 'axe')  # 旧代码会标成 knife

    def test_bottle_is_safe(self):
        r = self.run_with(probs(bottle=0.95, none=0.05))
        self.assertFalse(r['is_weapon'])  # 旧代码把 bottle 当危险品
        self.assertEqual(r['class'], 'bottle')

    def test_low_conf_is_safe(self):
        self.assertFalse(self.run_with(probs(knife=0.6, none=0.4))['is_weapon'])

    def test_margin_against_safe(self):
        self.det.weapon_conf_threshold = 0.4
        self.assertFalse(self.run_with(probs(stick=0.45, toy_stick=0.40, none=0.15))['is_weapon'])

    def test_steel_pipe_is_danger(self):
        r = self.run_with(probs(steel_pipe=0.85, none=0.1))
        self.assertTrue(r['is_weapon'])
        self.assertEqual(r['class'], 'steel_pipe')


def _img(path, seed):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(path)


class SplitTest(unittest.TestCase):
    def test_no_source_in_both(self):
        import split_by_source as sbs
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d, 'src'), Path(d, 'dst')
            for cls in ('axe', 'none'):
                (src / cls).mkdir(parents=True)
                for v in range(5):
                    for f in range(4):
                        _img(src / cls / f'{cls}vid{v}__f{f}.png', v * 10 + f)
            sbs.split(src, dst, 0.2, 0)
            tr = {p.name.split('__')[0] for p in (dst / 'train').rglob('*.png')}
            va = {p.name.split('__')[0] for p in (dst / 'val').rglob('*.png')}
            self.assertTrue(va)
            self.assertFalse(tr & va)


class NearDupTest(unittest.TestCase):
    def test_detects_copy(self):
        import near_dup_check as nd
        with tempfile.TemporaryDirectory() as d:
            tr, va = Path(d, 'train', 'knife'), Path(d, 'val', 'knife')
            tr.mkdir(parents=True); va.mkdir(parents=True)
            _img(tr / 'a.png', 1); _img(tr / 'b.png', 2)
            _img(va / 'a_copy.png', 1); _img(va / 'c.png', 3)
            per_cls, _ = nd.leak_report(tr.parent, va.parent, 4)
            self.assertEqual(per_cls['knife'], [1, 2])


if __name__ == '__main__':
    unittest.main()
