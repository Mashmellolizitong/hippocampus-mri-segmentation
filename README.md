# 海马体 MRI 多中心分割 · Hippocampus Multi-Center MRI Segmentation

ISICDM 2026 海马体分割挑战赛方案与可复现代码。

**方法：统一二值重构**——把左右海马合并为单前景做二值分割（Dataset504），配合边界加权损失与五折集成，再用确定性的连通域中线规则（ccLR）分左右；site1 与 site2 使用**同一套**流程（site2 额外把标签回映回原始 LIA 几何）。

官方 111 例验证集（官方评测代码 + 官方 GT）：**Dice 0.9329 / HD95 1.0970 mm**。

> 数据（图像与标签）来自挑战赛主办方，不随仓库分发；模型权重也未入库，见「模型权重」一节。

## 1. 结果

### 官方验证集（111 例：site1 27 例 + site2 84 例）

| 站点 | 例数 | Dice | HD95 (mm) |
|---|---|---|---|
| 总体 | 111 | **0.9329** | **1.0970** |
| site1 | 27 | 0.8858 | 1.2379 |
| site2 | 84 | 0.9481 | 1.0518 |

两站均为 binary1000 五折 + ccLR（site2 另回映 LIA）。逐例明细：`results/report_binary1000_official_detail.csv`。

### 与基线对比（严格五折 OOF，逐例 macro Dice / HD95）

| 分支 | 例数 | Dice | HD95 (mm) |
|---|---|---|---|
| 普通 nnU-Net (Dataset501) 基线 | 438 | 0.9022 | 3.144 |
| ├ site1 | 108 | 0.790 | 9.167 |
| └ site2 | 330 | 0.9389 | 1.173 |
| site2 二值重构 binary500 | 330 | 0.9464 | 1.013 |
| site2 二值重构 binary1000 | 330 | **0.9478** | **1.013** |

### 为什么用二值重构

- 三分类（背景/左/右）在 site1 上存在左右翻转失败病例；合并为单前景后，模型不再需要区分左右，翻转问题从根上消失。
- 左右归属交给确定性的后处理 ccLR（两个最大连通域质心按 world-x 排序），无需针对各模型的翻转修补。
- 边界加权损失显著提升边界质量：基线 HD95 3.144 mm → 二值重构约 1.0 mm 量级，Dice 与 HD95 同向改善。
- 同一套流程对 site1 / site2 通用，无需分站模型组合。

## 2. 方法总览

- **任务重构**：Dataset504 由 Dataset501（438 例 = site1 108 + site2 330）左右标签合并而来（非零→1）；1 mm T1w，RAS；site2 原始方向为 LIA。
- **模型**：nnU-Net 2.8.1 `3d_fullres` + 自定义训练器 `nnUNetTrainerBoundaryWeightedBinary1000`（先在 binary500 上 500ep，再续训到 1000ep），五折。
- **边界加权损失**：前景 Dice（`do_bg=False`）+ 边界加权 CE，
  `w = 1 + 2·exp(−d²/(2·2²))`（界面处约 3×）；最高分辨率输出用加权损失，其余尺度标准 CE + Dice 深监督。
- **推理**：五折 `checkpoint_final.pth` 概率平均 → argmax → 26 连通域 ccLR 分左右 → site2 把 RAS 标签最近邻回映到原 LIA 几何。

## 3. 目录结构

```text
.
├── README.md
├── requirements.txt
├── MANIFEST.md5
├── code/
│   ├── binary/            # ★ 统一推理管线（路径可移植）
│   │   ├── prepare_inputs.py   # 原始图像 → nnU-Net 输入 + case_map
│   │   ├── run_predict.sh      # 1000ep × 五折推理（亦支持 500ep）
│   │   ├── make_labels.py      # ccLR 分侧 + site2 回映 LIA
│   │   ├── pack_submission.py  # 组装提交 zip
│   │   ├── setup_nnunet.sh     # 生成 Dataset504 workspace
│   │   └── README.md
│   ├── eval/              # eval_hd95.py / eval_fold4_1000.py / eval_vanilla501_oof.py
│   ├── trainers/          # Binary1000 / Binary500 训练器 + 共享边界加权损失实现（BoundaryWeighted1000.py）
│   └── common/validate_submission_zip.py
├── training/
│   ├── dataset_json/      # Dataset501（来源）、Dataset504（二值）
│   ├── plans/             # Dataset501 / Dataset504 plans
│   └── splits/            # Dataset501 / Dataset504 五折划分
├── env/                   # 环境导出（见 env/README_env.md）
├── results/               # 成绩与逐例明细
└── weights/               # 权重放置目录（空，见「模型权重」）
```

## 4. 快速开始（统一二值推理管线）

### 4.0 准备权重

把权重放到仓库根目录 `weights/`（结构见「模型权重」）：主模型用 `binary1000`（五折 `checkpoint_final.pth`）。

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

### 4.3 五折推理（两站都用 binary1000）

```bash
bash code/binary/run_predict.sh 1000 work/inputs/site1     work/probs/site1_bin1000  0
bash code/binary/run_predict.sh 1000 work/inputs/site2_ras work/probs/site2_bin1000 0
```

### 4.4 ccLR 生成左右标签

```bash
python code/binary/make_labels.py --pred work/probs/site1_bin1000  --case-map work/inputs/case_map.json --out work/labels_site1_bin1000  --sites site1
python code/binary/make_labels.py --pred work/probs/site2_bin1000 --case-map work/inputs/case_map.json --out work/labels_site2_bin1000 --sites site2
```

### 4.5 组包

```bash
python code/binary/pack_submission.py   --site1 work/labels_site1_bin1000/site1   --site2 work/labels_site2_bin1000/site2   --out work/submission.zip --check-masks
```

## 5. 后处理与坐标约定

| 处理 | 适用 | 规则 |
|---|---|---|
| ccLR | 两站 | 26 连通域；两个最大连通域质心 world-x 均值作中线；x 小者 class1 |
| 回映 LIA | 仅 site2 | RAS 标签 `resample_from_to(..., order=0)` 回原 LIA 几何 |
| npz 轴序 | 全部 | nnU-Net 输出 CZYX |

## 6. 训练复现（可选）

Dataset504：拷贝 Dataset501 的 438 例图像，标签二值化（非零→1）；`dataset.json`/`plans`/`splits` 见 `training/`，plan 名 `nnUNetPlans_from501`。

```bash
# 500ep（预热）
nnUNetv2_train 504 3d_fullres F -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary500

# 1000ep（最终模型；在 500ep 权重基础上续训）
nnUNetv2_train 504 3d_fullres F -p nnUNetPlans_from501 -tr nnUNetTrainerBoundaryWeightedBinary1000   -pretrained_weights weights/binary500/fold_F/checkpoint_best.pth
```

训练在单卡 RTX 4090 上完成，单折约 15.6 GB 内存 + 8.3 GB 显存。

## 7. 模型权重

仓库不含权重文件（超过 GitHub 托管限制）。如需复现请联系作者。放置结构：

```text
weights/
├── binary1000/fold_0..4/checkpoint_final.pth   # 5，主模型（1000ep）
└── binary500/fold_0..4/checkpoint_best.pth     # 5，1000ep 的初始化权重
```

## 8. 环境

两套环境导出在 `env/`（说明见 `env/README_env.md`）：

| 环境 | 平台 | Python | PyTorch / CUDA | nnU-Net | MONAI | 用途 |
|---|---|---|---|---|---|---|
| Haima | Windows 11 · RTX 3060 Laptop | 3.12.15 | 2.11.0+cu128 | 2.8.1 | 1.6.2 | 完整推理复现（111 例与官方一致） |
| isicdm-hippo | Linux · RTX 4090 | 3.11.18 | 2.14.1+cu126 | 2.8.1 | 1.6.2 | 训练 / 推理主环境 |

推理单折显存 < 10 GB。

## 9. 结果文件

- `results/report_binary1000_official_detail.csv` — 官方验证集 111 例逐例评测明细
- `results/official_scores.md` — 成绩汇总
- `results/vanilla501_oof.json`、`hd95_vanilla501.json` — 基线 OOF
- `results/fold4_1000_oof.json`、`hd95_fold4_1000.json` — binary1000 fold4 OOF

## 10. 许可与致谢

- 本仓库代码仅用于研究与赛题复现；挑战赛数据版权归主办方，请勿另行分发。
- 方法基于 [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)（Isensee et al., Nature Methods 2021）与 [metrics reloaded](https://github.com/loli/metrics-reloaded)。
- © 2026 Weiqi Dai, Wenhao Zhang, Peishan Zhong
