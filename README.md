# 弧矢 Hushi · 持械告警

**Pose-guided armed-person alerting for CCTV** — 让值班员不用一直盯着几十块屏幕，只在"有人手里拿着刀、棍、钢管"时才被叫醒。

> 弧矢是中国古代星官，弓箭的形状，箭头指向天狼星。这个项目做的也是同一件事：把注意力瞄准真正的威胁。

![架构图](demo/results/architecture_diagram.svg)

## 为什么做

- **人盯屏幕靠不住。** 监控研究里，值班员同时看 1、4、6、9 块屏幕时，发现事件的准确率分别约为 85%、74%、58%、53%；注意力在 20 分钟左右就降到不可接受的水平（[IAHSS 安保监控最佳实践](https://iahssf.org/best-practices/security-system-monitoring-in-healthcare-facilities/3/)）。学校、小区、夜间小店的监控室往往只有一个人。
- **国内的威胁主要是冷兵器。** 校园和幼儿园的恶性事件多为持刀伤人，而常见的校园 AI 方案清单里并没有"持械"这一项：华为云 VIAS 的算法包（[产品说明](https://support.huaweicloud.com/productdesc-vias/vias_01_0005.html)）和深圳龙岗区四所学校的校园 AI 监测方案（[方案文本](https://www.lg.gov.cn/attachment/1/1592/1592945/12224362.pdf)）覆盖的是聚集、徘徊、倒地、入侵、烟火等。
- **国外产品以枪为主，且翻过车。** Evolv 安检门漏掉了一把 7 英寸的刀，学生被刺伤，调高灵敏度后误报率达 50%，后被美国 FTC 处罚（[FTC 公告](https://www.ftc.gov/news-events/news/press-releases/2024/11/ftc-takes-action-against-evolv-technologies-deceiving-users-about-its-ai-powered-security-screening)）；Omnilert 在纳什维尔一所高中因机位问题没看到枪（[Gizmodo](https://gizmodo.com/schools-ai-gun-detector-failed-to-detect-gun-in-nashville-school-shooting-2000554573)）；ZeroEyes 每条告警都要人工复核，曾把话剧道具枪报成真枪（[Yahoo News](https://www.yahoo.com/news/college-security-system-flagged-theater-071025627.html)）。

## 它做什么

把"每个人手里拿着什么"变成一个**持续确认过的人员状态**：

1. 找到画面里的人和他的两只手腕；
2. 只把手部区域送进分类器，判断是刀、斧、锤、棍、钢管，还是空手、水瓶、玩具棒这类"像但安全"的东西；
3. 同一个人连续多帧都持械才告警，并给出是哪个画面、哪个人、哪只手、拿的是什么；
4. 可选：划定危险区域，持械的人踏进去才升级告警。

## 方法与设计取舍

```mermaid
flowchart LR
    A[视频帧] --> B[YOLOv8n-Pose<br/>人体框 + 17 关键点]
    B --> C[按手腕点动态裁剪<br/>左右手各一块]
    C --> D[YOLOv8n-cls<br/>8 类手部分类]
    D --> E{危险品概率 ≥ 阈值<br/>且高出安全类一定差值?}
    E -- 否 --> F[安全]
    E -- 是 --> G[该人 15 帧窗口<br/>持械占比 ≥ 60%?]
    G -- 是 --> H[告警 + 可选 ROI 升级]
    G -- 否 --> F
```

**1. 看"手"，不看整张画面。** 刀在 4K 监控画面里往往只有几十个像素，整图检测很难学。先用姿态模型找到手腕，再裁出手部区域放大到 224×224，分类器只需要回答"这只手里拿着什么"，小数据也能训。这个思路在学术上有先例：Ruiz-Santaquiteria 等人 2020 年用 OpenPose 的肘、腕点框出手部区域来检测手枪，在 Monash Guns 测试集上把 AP 从 24.7 提到 34.7（[arXiv:2010.13753](https://arxiv.org/abs/2010.13753)）。本项目把它用到**冷兵器**，并换成能实时运行的 n 级模型。

**2. "像武器但安全"是一等公民。** 分类器里专门有 bottle（水瓶）、toy_stick（泡泡棒、玩具棍）和 none 三个安全类。判定时不用 argmax，而是要求"最高危险品概率 ≥ 阈值，并且比最高安全类高出一定差值"，空手和日常物品不会被硬塞进某个危险类。

**3. 告警是"人"的状态，不是"帧"的结果。** 每个人维护 15 帧滑动窗口，持械帧占比 ≥ 60% 才告警；配合卡尔曼滤波追踪，遮挡交叉时 ID 不乱。危险区域用脚底中心点判定，不受人弯腰、抬手影响。

**为什么不直接训一个端到端检测器？** 两阶段可以分别评估、分别替换：姿态模型直接用 COCO 上的成熟权重，分类器只学手部局部；出了误报能定位到是"手腕点找错了"还是"手里的东西认错了"。代价是推理多一步、依赖姿态质量（背对镜头、手被挡住时会漏）。

## 和已有方案的区别

| 方案 | 检测对象 | 方式 | 主要短板 |
|---|---|---|---|
| Evolv（安检门） | 枪、刀等金属物 | 电磁感应 + AI，需要人走过门 | 漏刀、误报水瓶和笔记本，被 FTC 处罚（[来源](https://www.ftc.gov/news-events/news/press-releases/2024/11/ftc-takes-action-against-evolv-technologies-deceiving-users-about-its-ai-powered-security-screening)） |
| ZeroEyes / Omnilert（视频） | 主要是枪 | 视频 AI + 人工复核 | 依赖机位，看不到就报不了；需要 7×24 复核团队（[来源](https://www.yahoo.com/news/college-security-system-flagged-theater-071025627.html)） |
| GitHub 上的 YOLO 武器检测（如 [Weapons-and-Knives-Detector-with-YOLOv8](https://github.com/JoaoAssalim/Weapons-and-Knives-Detector-with-YOLOv8)） | 枪、刀 | YOLOv8 迁移学习 | README 未提到姿态、时序确认或"像但安全"的负类 |
| **弧矢（本项目）** | 刀、斧、锤、棍、钢管 | 姿态引导手部分类 + 时序确认 + ROI | 数据仍需重建（见下），姿态失败时会漏 |

## 结果（如实）

### 同源验证集（偏乐观，仅作参考）

| 模块 | 指标 | 值 |
|---|---|---|
| 阶段 1 Pose（独立验证 2026-08-10） | Box mAP50 / Pose mAP50 / Pose mAP50-95 | 0.875 / 0.802 / 0.534 |
| 阶段 2 分类（8 类） | Top-1 | 0.882（验证集约 144 张，与训练集来自同一批视频） |
| 速度 | 4K 视频，RTX 4070 Laptop | 约 34 FPS |

### 外部视频测试（2026-11-23）

| 场景 | 结果 |
|---|---|
| 工厂监控，空手工人 | 约 31% 的帧被误判为 axe |
| 真实场景的刀、球棒 | 基本认不出 |

**结论：** 同源验证集上的 0.882 不能代表真实泛化能力。原因已定位为训练数据同源（约 86% 来自少量视频的逐帧截取），详细审计和重建计划见 [docs/DATASET.md](docs/DATASET.md)。后续结果统一按 [benchmark/README.md](benchmark/README.md) 的口径记录：误报/摄像头·小时、事件召回、告警延迟。

## 快速开始

```bash
pip install -r requirements.txt

# 单张图片：输出 result_v2.jpg
python src/predict.py --image demo/results/demo_detection_sample.jpg

# 视频
python src/predict.py --video demo/videos/demo_armed_action.mp4

# 完整演示（卡尔曼追踪、ROI 交互、批量推理）
python scripts/demo_presentation.py --mode armed --video demo/videos/demo_armed_action.mp4
python scripts/demo_presentation.py --mode roi   --video demo/videos/demo_roi_rules.mp4
python scripts/demo_presentation.py --mode armed --camera 0

# 不需要 GPU 和权重的单元测试
python -m unittest discover tests
```

单张图片只有 1 帧，时序窗口攒不够 10 帧，所以只会标出"持械"而不会出 ALERT，这是设计如此。

## 目录结构

```
├── src/
│   ├── predict.py                  # 核心检测器：动态裁剪 + 阈值/差值判定 + 时序窗口 + ROI
│   ├── train_stage1_pose.py        # 阶段 1 训练入口
│   ├── train_stage2_classifier.py  # 阶段 2 训练入口（先冻结 backbone，再解冻微调）
│   ├── datasets/                   # COCO → YOLO-Pose、检测 → 分类 的格式转换
│   └── models/模型配置说明.md
├── scripts/
│   ├── demo_presentation.py        # 演示：卡尔曼追踪、行为序列、ROI 交互、误报裁剪保存
│   ├── evaluate_models.py          # 分阶段评估
│   └── roi_editor.py               # 危险区域多边形编辑
├── tools/
│   ├── near_dup_check.py           # 感知哈希查 train/val 近重复，量化数据泄露
│   └── split_by_source.py          # 按视频来源划分 train/val
├── tests/test_core.py              # 类别映射、来源划分、近重复检测的单元测试
├── benchmark/README.md             # 外部基准协议与结果记录
├── configs/                        # 训练超参数、ROI 配置
├── weights/                        # 官方预训练权重 + 本项目微调权重
├── demo/                           # 演示视频、效果图、训练曲线、架构图
└── docs/
    ├── DATASET.md                  # 数据审计与重建计划
    └── REPORT.md                   # 2026 年 8 月阶段报告（历史记录）
```

## 已知局限

1. **数据同源**：分类数据约 86% 来自少量视频逐帧截取，axe、hammer 各只来自 2～3 段视频，bubble_wand 视频同时进了 bottle 和 toy_stick 两个类。
2. **阶段 1 的微调意义不明**：在 COCO val2017 子集上微调官方 pose 权重，和官方数字不可比；计划改用官方权重，并在监控视角上单独评估手腕点。
3. **依赖姿态**：背对镜头、手被遮挡、人太远时手腕点不准，后面的分类也跟着错。
4. **演示脚本的阈值按模式分别调过**（normal 0.95 / armed 0.40 / roi 0.50），换场景需要重新标定，计划改成一套阈值。
5. **类别有限**：不含枪支；刀没有区分管制与非管制。
6. **只在单路视频上测过速度**，未做 TensorRT 导出和多路并发压测。

## 路线图

- [x] 推理代码按类别名取危险品（旧版按下标取，会把 bottle 当危险品、把 axe 标成 knife）
- [ ] 用 `tools/near_dup_check.py` 量化泄露比例，按来源重新划分并重训，给出诚实的 Top-1
- [ ] 建立外部基准，按"误报/摄像头·小时、事件召回、告警延迟"报告
- [ ] 补数据：公开数据集 + 自拍道具视频 + 难负样本挖掘
- [ ] 裁剪尺寸改按前臂长度；阈值在外部基准上用 PR 曲线统一选取
- [ ] 导出 ONNX / TensorRT，部署到边缘盒子

## 伦理与隐私

- **用途边界**：本项目只判断"手里是否拿着危险物品"，不做人脸识别、不做身份追踪、不做情绪或"可疑人员"画像。告警是给值班员的提示，最终判断由人做出。
- **误报的代价**：误报会让无辜的人被盘问，漏报会让人误以为安全。任何部署都应先在当地场景上测误报率，并保留人工复核环节。
- **数据**：仓库不包含训练数据。重建数据时，自拍视频需征得出镜者同意，公开数据集遵守各自许可证。演示素材仅用于展示，不用于再分发。
- **合规**：在公共场所部署视频分析，应遵守当地关于视频监控和个人信息保护的法律法规，并设置清晰的告知。

## 致谢与参考

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)：姿态与分类模型、训练框架（AGPL-3.0）
- [COCO Keypoints](https://cocodataset.org/#keypoints-2017)：人体关键点数据
- [Roboflow Universe](https://universe.roboflow.com/)：部分公开武器图片
- J. Ruiz-Santaquiteria et al., *Handgun detection using combined human pose and weapon appearance*, 2020（[arXiv:2010.13753](https://arxiv.org/abs/2010.13753)）：姿态引导手部区域的先行工作
- [OD-WeaponDetection](https://datasetninja.com/od-weapon-detection-sohas-classification)：计划引入的公开数据集，含刀和手机、钱包等相似物体

## License

代码以 MIT License 发布，详见 [LICENSE](LICENSE)。本项目依赖的 Ultralytics 采用 AGPL-3.0，商用或闭源分发前请确认其许可条款。
