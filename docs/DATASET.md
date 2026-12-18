# 数据审计与重建计划

这份文档记录当前数据的真实情况、它对指标的影响，以及下一版要怎么修。写在前面的原则：**宁可数字难看，也要数字可信。**

## 1. 现状审计

### 阶段 1：人体与手腕关键点（YOLOv8n-Pose）

| 项目 | 情况 |
|---|---|
| 训练数据 | COCO val2017 中含人体的 2,087 张 |
| 验证数据 | 另取 232 张（16 张标注异常，实际 216 张） |
| 训练轮数 | 30 epochs（`weights/pose_best.pt` 内记录） |
| 训练时验证指标 | Box mAP50 0.847，Pose mAP50 0.530，Pose mAP50-95 0.154 |
| 独立验证（2026-08-10） | Box mAP50 0.875，Pose mAP50 0.802，Pose mAP50-95 0.534 |

**问题**
- Ultralytics 官方 pose 权重用 COCO train2017 训练、val2017 验证（[Ultralytics COCO-Pose 文档](https://docs.ultralytics.com/ru/datasets/pose/coco)）。在 val2017 子集上再微调，等于用官方的"考试卷"做训练，**没法说明微调带来了提升，也没法和官方数字比**。
- 训练时 Pose mAP50-95 只有 0.154，和独立验证的 0.534 差距很大，旧 README 把它解释为"训练时有数据增强"，这个解释不成立（Ultralytics 验证不做训练增强），原因待查。
- 本项目真正关心的是**监控俯视角下手腕点准不准**，COCO 的 mAP 反映不了这一点。

### 阶段 2：手部区域分类（YOLOv8n-cls）

| 项目 | 情况 |
|---|---|
| 类别（以权重为准） | axe, bottle, hammer, knife, none, steel_pipe, stick, toy_stick（8 类） |
| 危险 / 安全划分 | 危险：axe, hammer, knife, steel_pipe, stick；安全：none, bottle, toy_stick |
| 训练集 | 约 3,528 张 224×224 手部裁剪 |
| 验证集 | 约 144 张（由 Top-1 0.88194 = 127/144 反推） |
| 来源构成 | 演示视频逐帧截取约 86%，Roboflow 公开数据约 7%，COCO 裁剪约 4.5% |
| 训练 | `train_v5_freeze`，计划 80 epochs，第 32 轮中断，最佳第 7 轮 Top-1 0.882 |

**问题**
1. **同源泄露**：train 和 val 来自同一批视频，相邻帧几乎一样，Top-1 0.882 偏乐观。训练最后三轮 Top-1 在 0.77 / 0.63 / 0.59 之间大幅波动，也说明验证集太小、不稳定。
2. **类别 = 视频**：axe、hammer 100% 来自 2～3 段视频，模型很可能学到的是"那段视频的背景和衣服"，不是斧头本身。
3. **同一视频进两个类**：bubble_wand 视频同时用于 bottle 和 toy_stick。
4. **外部视频测试（2026-11-23，本地记录，素材不随仓库发布）**：工厂监控视频里空手工人约 31% 的帧被判为 axe；真实场景里的刀和球棒认不出。这和上面三点的推断一致。

## 2. 修复计划

按投入产出排序。每一步都在**同一套外部基准**（见 `benchmark/README.md`）上前后对比，结果写进 README 的"实验记录"。

| 优先级 | 做什么 | 怎么验证 | 工具 |
|---|---|---|---|
| P0 | 推理代码按类别名取危险品（已在本分支修复） | `python -m unittest discover tests` | — |
| P1 | 量化泄露：统计 val 中与 train 近重复的比例 | 报告"val 中 X% 与 train 近重复" | `tools/near_dup_check.py` |
| P1 | 按视频来源重新划分 train/val，重训分类器，得到诚实的 Top-1 | 新旧 Top-1 并排写进 README | `tools/split_by_source.py` |
| P1 | 阶段 1 改用官方 pose 权重（yolov8n-pose 或更新的 YOLO26n-pose），自建 100～200 帧监控视角手腕标注，比较官方 vs 微调的手腕 PCK | 手腕点误差 / PCK@0.1 | — |
| P2 | 补数据：用公开数据集 OD-WeaponDetection（含 knife 和 smartphone、钱包等"像武器的日常物品"，CC BY-SA 4.0，[介绍页](https://datasetninja.com/od-weapon-detection-sohas-classification)）替换部分视频帧 | 外部基准误报率、召回 | — |
| P2 | 自己拍：找同学用道具（玩具刀、擀面杖、雨伞、手机、水杯）在不同场景、不同机位录制，每段视频只进 train 或 val 之一；拍摄前征得出镜同意 | 同上 | — |
| P2 | 难负样本挖掘：把演示脚本 `--save-fp` 存下的误报裁剪加入 none 类再训 | 误报/小时 | `scripts/demo_presentation.py --save-fp` |
| P3 | 裁剪框按前臂长度（肘到腕距离）定尺寸，代替按人体框比例 | 近景/远景分组召回 | — |
| P3 | 统一演示脚本的阈值（现在 normal 0.95 / armed 0.40 / roi 0.50 是按演示视频分别调的），改为一套阈值 + 外部基准上画 PR 曲线选点 | PR 曲线 | — |

## 3. 文件命名约定（重建数据时遵守）

`<类别>/<来源ID>__<帧号>.jpg`，例如 `knife/vid017__f000342.jpg`。来源 ID 是视频或图片集的编号，`tools/split_by_source.py` 依赖它把同一来源整体分到 train 或 val。
