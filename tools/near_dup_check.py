"""用感知哈希（dHash）找出训练集与验证集之间的近重复图片，量化数据泄露。

用法：
    python tools/near_dup_check.py --train data/classification/train --val data/classification/val --max-dist 6

输出：val 里有多少张在 train 中存在汉明距离 <= max-dist 的"近似同一帧"，按类别统计。
只依赖 Pillow 和 numpy。
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def dhash(path: Path, size: int = 8) -> int:
    img = Image.open(path).convert('L').resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def collect(root: Path):
    out = []
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() in IMG_EXT:
            out.append((p.parent.name, p, dhash(p)))
    return out


def leak_report(train_root: Path, val_root: Path, max_dist: int):
    train = collect(train_root)
    val = collect(val_root)
    if not train or not val:
        raise SystemExit('train 或 val 目录里没有图片')
    th = np.array([h for _, _, h in train], dtype=np.uint64)
    per_cls = defaultdict(lambda: [0, 0])  # cls -> [leaked, total]
    examples = []
    for cls, p, h in val:
        x = np.bitwise_xor(th, np.uint64(h))
        dist = np.array([bin(int(v)).count('1') for v in x])
        j = int(dist.argmin())
        per_cls[cls][1] += 1
        if dist[j] <= max_dist:
            per_cls[cls][0] += 1
            if len(examples) < 10:
                examples.append((p, train[j][1], int(dist[j])))
    return per_cls, examples


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--train', required=True, type=Path)
    ap.add_argument('--val', required=True, type=Path)
    ap.add_argument('--max-dist', type=int, default=6, help='dHash 汉明距离阈值（64 位），越小越严格')
    a = ap.parse_args()
    per_cls, examples = leak_report(a.train, a.val, a.max_dist)
    leaked = sum(v[0] for v in per_cls.values())
    total = sum(v[1] for v in per_cls.values())
    print(f'val 中与 train 近重复的图片：{leaked}/{total} ({leaked / total:.1%})')
    for cls in sorted(per_cls):
        l, t = per_cls[cls]
        print(f'  {cls:12s} {l:4d}/{t:<4d} ({l / t:.0%})')
    for v, t, d in examples:
        print(f'  例：{v.name} ~ {t.name} (距离 {d})')


if __name__ == '__main__':
    main()
