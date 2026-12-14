# 海马体 MRI 多中心分割 · Hippocampus Multi-Center MRI Segmentation

ISICDM 2026 海马体分割挑战赛方案与可复现代码。在官方 111 例会公开验证集上取得 **Dice 0.9327 / HD95 1.0985 mm**（官方评测代码口径）。本仓库为赛后整理版：包含完整推理管线、训练配置、训练器与结果记录。

> 数据（图像与标签，含提交标签文件）来自挑战赛主办方，**不随仓库分发**；模型权重大（约 7 GB）也未入库，见「模型权重」一节。

## 1. 结果

### 官方验证集（111 例：site1 27 例 + site2 84 例）

| 站点 | 例数 | Dice | HD95 (mm) |
|---|---|---|---|
| 总体 | 111 | **0.9327** | **1.0985** |
| site1 | 27 | 0.8848 | 1.2439 |
| site2 | 84 | 0.9481 | 1.0518 |

同一测试集上的离线对照（官方评测代码 + 官方 GT，非榜单提交）：site1 改用二值重构模型后整体 **0.9327–0.9329 / 1.0956–1.0970**，与正式提交方案相当或略优（Dice 持平~略升、HD95 更好）。

### 严格五折 OOF（438 例，逐例 macro Dice / HD95）

| 分支 | 例数 | Dice | HD95 (mm) |
|---|---|---|---|
| 普通 nnU-Net (Dataset501) 基线 | 438 | 0.9022 | 3.144 |
| ├ site1 | 108 | 0.790 | 9.167 |
| └ site2 | 330 | 0.9389 | 1.173 |
| site1 四模型融合 + sidefix + LCC | 108 | 0.8832 | 1.279 |
| site2 binary500 | 330 | 0.9464 | 1.013 |
| site2 binary1000 | 330 | 0.9478 | 1.013 |
| 最终系统（site1 融合 + site2 binary1000） | 438 | 0.9319 | 1.079 |

完整逐次提交成绩见 `results/official_scores.md`，逐例明细在各 `results/*.csv` / `results/*.json`。

## 2. 方法总览

两个站点（中心）的标签形态差异很大，因此采用**分站管线**：

- **site1：四模型概率融合**
  - 模型成员：nnU-Net Dataset501（1000 ep）、nnU-Net Dataset502（site1 子集，1000 ep）、SegResNetDS（400 ep）、U-Mamba Bot400
  - 每成员五折概率 → 逐折 sidefix → 折平均 → 加权 `(0.15, 0.15, 0.10, 0.60)` → argmax → 每类 LCC
- **site2：二值重构（左右合并为单前景）**
  - 训练：Dataset504（由 Dataset501 左右合并得到，438 例）
  - 推理：binary1000 五折概率平均 → ccLR 分侧 → 回映原始 LIA 几何
- **边界加权损失**（二值重构 500/1000ep）：前景 Dice（`do_bg=False`）+ 边界加权 CE，权重
  `w = 1 + 2·exp(−d²/(2·2²))`（界面处约 3×）；最高分辨率输出用加权损失，其余尺度标准 CE + Dice 深监督。
- **数据事实**：Dataset501 = 438 例（site1 108 + site2 330），1 mm T1w，RAS；site2 原始方向为 LIA，Dataset502 = site1 108 例，Dataset504 = 二值版 438 例。

## 3. 目录结构

```text
.
├── README.md
├── requirements.txt
├── MANIFEST.md5
├── code/
│   ├── binary/            # ★ 通用二值推理管线（推荐入口，路径可移植）
│   │   ├── prepare_inputs.py   # 原始图像 → nnU-Net 输入 + case_map
│   │   ├── run_predict.sh      # 500/1000ep × 五折推理
│   │   ├── make_labels.py      # ccLR 分侧 + site2 回映 LIA
│   │   ├── pack_submission.py  # 组装提交 zip
│   │   ├── setup_nnunet.sh     # 生成 Dataset504 workspace
│   │   └── README.md
│   ├── site1/             # 四模型融合（含留档命令行）
│   ├── site2_binary/      # 早期提交脚本（留档）
│   ├── site2_v3/          # site2 501+503 融合实验（留档）
│   ├── data/              # 子集数据集构建工具
│   ├── eval/              # OOF / HD95 / 权重扫描等评测脚本
│   ├── trainers/          # Binary500 / Binary1000 / BoundaryWeighted / UMambaBot400
│   └── common/            # 提交包校验
├── training/
│   ├── train_segresnetds_site1.py
│   ├── dataset_json/      # Dataset501/502/503/504
│   ├── plans/             # nnU-Net plans
│   └── splits/            # 五折划分
├── env/                   # 三套环境导出（见 env/README_env.md）
├── results/               # 成绩、逐例明细、OOF JSON
└── weights/               # 权重放置目录（空，见「模型权重」）
```

> 说明：`code/site1`、`code/site2_binary`、`code/site2_v3`、`code/eval` 中部分脚本保留了开发时的绝对路径占位符 `/path/to/workspace` 与 `$HOME`，使用前请按本机环境替换；**推荐使用 `code/binary/` 的通用管线**。

## 4. 快速开始：通用二值推理管线（推荐）

只依赖 nnU-Net 2.8.1 + 本仓库 `code/trainers`，不需要 U-Mamba。

### 4.0 准备权重

把下载好的权重放到仓库根目录 `weights/`（结构见「模型权重」）。

### 4.1 建 nnU-Net workspace

```bash
bash code/binary/setup_nnunet.sh $PWD/nnunet_ws
export nnUNet_raw=$PWD/nnunet_ws/raw
export nnUNet_preprocessed=$PWD/nnunet_ws/preprocessed
export nnUNet_results=$PWD/nnunet_ws/results
export nnUNet_extTrainer=$PWD/code/trainers
```

### 4.2 准备输入

```bash
python code/binary/prepare_inputs.py   --data-root /path/to/datasetB   --out work/inputs
# 输出：
# work/inputs/site1/<s1_labelNNN>_0000.nii.gz
# work/inputs/site2_ras/<s2_labelNNN>_0000.nii.gz
# work/inputs/case_map.json
```

- 输入目录约定：`site1/image/s1_imageNNN.nii.gz`、`site2/image/s2_imageNNN.nii.gz`
- site2 原图为 LIA：管线保存一份 RAS 副本用于推理，并在 `case_map.json` 记录原 LIA 图像路径，供标签回映。

### 4.3 五折推理

```bash
bash code/binary/run_predict.sh 500  work/inputs/site1      work/probs/site1_bin500  0
bash code/binary/run_predict.sh 1000 work/inputs/site2_ras  work/probs/site2_bin1000 0
```

### 4.4 ccLR 生成左右标签

```bash
python code/binary/make_labels.py --pred work/probs/site1_bin500  --case-map work/inputs/case_map.json --out work/labels_site1_bin500  --sites site1
python code/binary/make_labels.py --pred work/probs/site2_bin1000 --case-map work/inputs/case_map.json --out work/labels_site2_bin1000 --sites site2
```

### 4.5 组包

```bash
python code/binary/pack_submission.py   --site1 work/labels_site1_bin500/site1   --site2 work/labels_site2_bin1000/site2   --out work/submission.zip --check-masks
```

## 5. site1 四模型融合（可选）

1. 将 `site1_501`、`site1_502`、`site1_segresnetds`、`site1_umamba` 四组权重放入 `weights/`。
2. 输入复用 4.2 的 `work/inputs/site1`。
3. 四成员五折生成概率（`--save_probabilities`）：
   - 501：`nnUNetv2_predict -i work/inputs/site1 -o probs/501/fold_$F -d 501 -c 3d_fullres -f $F -chk checkpoint_best.pth --save_probabilities`
   - 502：同上，`-d 502`
   - SegResNetDS：`python code/site1/predict_segresnetds_site1.py --fold $F --folds-root weights/site1_segresnetds --inputs work/inputs/site1 --output probs/src`
   - U-Mamba（`umamba` 环境）：`nnUNetv2_predict ... -d 502 -tr nnUNetTrainerUMambaBot400 -chk checkpoint_best.pth --save_probabilities`
   - 需把 501/502 权重放到各自 `nnUNet_results/.../fold_N/` 下，并把 `training/plans/Dataset501_nnUNetPlans.json`、`Dataset502_nnUNetPlans.json` 作为 `plans.json`、对应 `dataset.json` 放到模型目录。
4. 融合：编辑 `code/site1/make_v5_submission.py` 顶部路径（`IN`、`P501`、`P502`、`PSRC`、`PUM`、`OUT`、`SITE2_LABELS`、`ZIP`），或仅用它生成 site1 标签再用 `code/binary/pack_submission.py` 组包。
   - 规则：逐折 sidefix → 五折平均 → 加权 `(0.15, 0.15, 0.10, 0.60)` → argmax → 每类 LCC。

## 6. 后处理与坐标约定

| 处理 | 适用 | 规则 |
|---|---|---|
| sidefix | site1 四成员、逐折 | class1(左) 概率质心 world-x 应 < class2(右)；违反则交换两通道 |
| LCC | site1 融合最终标签 | 每类保留最大 26-连通域 |
| ccLR | 两站二值输出 | 26 连通域；两个最大连通域质心 world-x 均值作中线；x 小者 class1 |
| 回映 LIA | 仅 site2 | RAS 标签 `resample_from_to(..., order=0)` 回原 LIA 几何 |
| npz 轴序 | 全部 | nnU-Net 输出 CZYX；SegResNetDS 输出 CXYZ，脚本自动兼容 |

## 7. 训练复现（可选）

Dataset504：拷贝 Dataset501 的 438 例图像，标签二值化（非零→1）；`dataset.json`/`plans`/`splits` 见 `training/`，plan 名 `nnUNetPlans_from501`。

```bash
# 500ep 二值
nnUNetv2_train 504 3d_fullres F -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary500

# 1000ep 二值（在 500ep 权重基础上续训）
nnUNetv2_train 504 3d_fullres F -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary1000   -pretrained_weights weights/binary500/fold_F/checkpoint_best.pth
```

501/502（1000ep）、SegResNetDS（400ep）、U-Mamba Bot400 的配置见 `training/` 与 `code/trainers/`；训练在单卡 RTX 4090 上完成，单折约 15.6 GB 内存 + 8.3 GB 显存。

## 8. 模型权重

仓库不含权重文件（共 30 个 checkpoint，约 7 GB，超过 GitHub 托管限制）。如需复现请联系作者。

放置结构：

```text
weights/
├── binary500/fold_0..4/checkpoint_best.pth          # 5，500ep
├── binary1000/fold_0..4/checkpoint_final.pth        # 5，1000ep
├── site1_501/fold_0..4/checkpoint_best.pth          # 5
├── site1_502/fold_0..4/checkpoint_best.pth          # 5
├── site1_segresnetds/fold_0..4/best_model.pt        # 5
└── site1_umamba/fold_0..4/checkpoint_best.pth       # 5
```

- 只跑二值管线：只需 `binary500` / `binary1000` 共 10 个。
- 跑四模型融合：还需 `site1_*` 四组 20 个 + U-Mamba 环境。

## 9. 环境

三套环境完整导出在 `env/`（说明见 `env/README_env.md`）：

| 环境 | 平台 | Python | PyTorch / CUDA | nnU-Net | MONAI | 用途 |
|---|---|---|---|---|---|---|
| Haima | Windows 11 · RTX 3060 Laptop | 3.12.15 | 2.11.0+cu128 | 2.8.1 | 1.6.2 | 完整推理复现（111 例与官方一致） |
| isicdm-hippo | Linux · RTX 4090 | 3.11.18 | 2.14.1+cu126 | 2.8.1 | 1.6.2 | 主训练/推理环境 |
| umamba | Linux · RTX 4090 | 3.10.22 | 2.0.1+cu118 | 2.1.1 (U-Mamba fork) | 1.3.0 | 仅 site1 融合的 U-Mamba 成员 |

推理单折显存 < 10 GB；二值管线不需要 U-Mamba 环境。

## 10. 结果与记录文件

- `results/official_scores.md` — 各次提交成绩、OOF 与离线官方评测汇总
- `results/vanilla501_oof.json`、`hd95_*.json`、`member_sweeps.json`、`weight_sweep.json` — 基线/融合/扫描的逐项指标
- `results/*_official_detail.csv` — 官方口径逐例明细（仅指标，不含影像/标签）

## 11. 许可与致谢

- 本仓库代码仅用于研究与赛题复现；挑战赛数据版权归主办方，请勿另行分发。
- 方法基于 [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)（Isensee et al., Nature Methods 2021）、[U-Mamba](https://github.com/bowang-lab/U-Mamba)（Ma et al., 2024）、[MONAI](https://monai.io) 的 SegResNetDS，以及 [metrics reloaded](https://github.com/loli/metrics-reloaded)。
- © 2026 Weiqi Dai, Wenhao Zhang, Peishan Zhong
