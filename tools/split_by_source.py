"""按"视频来源"划分训练/验证集，杜绝同一段视频的相邻帧同时出现在 train 和 val。

为什么需要：旧数据集约 86% 是从少量视频逐帧截出来的，随机划分时相邻帧会分到两边，
验证集准确率因此虚高（README 里的 Top-1 0.882 就有这个问题）。

用法：
    python tools/split_by_source.py --src data/classification_all --dst data/classification_grouped --val-ratio 0.2

约定：
    输入目录结构为 <src>/<类别名>/<图片>；
    来源 ID 取文件名里第一个 "__" 之前的部分（例如 vidA__f000123.jpg -> vidA），
    没有 "__" 时用 --source-regex 指定，或整张图自成一组。
    同一来源的所有图片（跨类别）只会进入 train 或 val 之一。
"""
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def source_id(name: str, pattern):
    if pattern is not None:
        m = pattern.search(name)
        if m:
            return m.group(1) if m.groups() else m.group(0)
    stem = Path(name).stem
    return stem.split('__', 1)[0] if '__' in stem else stem


def split(src: Path, dst: Path, val_ratio: float, seed: int, pattern=None, copy=True):
    groups = defaultdict(list)  # source -> [(cls, path)]
    for cls_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for img in sorted(cls_dir.iterdir()):
            if img.suffix.lower() in IMG_EXT:
                groups[source_id(img.name, pattern)].append((cls_dir.name, img))

    sources = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(sources)
    total = sum(len(v) for v in groups.values())
    val_sources, n_val = set(), 0
    for s in sources:
        if n_val >= total * val_ratio:
            break
        val_sources.add(s)
        n_val += len(groups[s])

    stats = defaultdict(lambda: {'train': 0, 'val': 0})
    for s, items in groups.items():
        part = 'val' if s in val_sources else 'train'
        for cls, img in items:
            out = dst / part / cls / img.name
            out.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copy2 if copy else shutil.move)(img, out)
            stats[cls][part] += 1
    return stats, len(sources), len(val_sources)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--src', required=True, type=Path)
    ap.add_argument('--dst', required=True, type=Path)
    ap.add_argument('--val-ratio', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--source-regex', default=None, help='从文件名提取来源 ID 的正则（取第 1 个分组）')
    ap.add_argument('--move', action='store_true', help='移动而不是复制')
    a = ap.parse_args()
    pat = re.compile(a.source_regex) if a.source_regex else None
    stats, n_src, n_val = split(a.src, a.dst, a.val_ratio, a.seed, pat, copy=not a.move)
    print(f'来源数 {n_src}，其中 {n_val} 个进入 val')
    for cls in sorted(stats):
        print(f"  {cls:12s} train={stats[cls]['train']:5d}  val={stats[cls]['val']:5d}")
    empty = [c for c in stats if stats[c]['val'] == 0]
    if empty:
        print('注意：这些类别在 val 里没有样本，说明它们只来自极少数视频，需要补数据：', ', '.join(empty))


if __name__ == '__main__':
    main()
