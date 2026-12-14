# 二值重构推理管线（binary500 / binary1000）

只依赖 nnU-Net 2.8.1 + 本仓库 `code/trainers`，不需要 U-Mamba。

> 本仓库不含权重文件（约 7 GB，见根目录 README「模型权重」一节）；请先把权重放到仓库根目录 `weights/`，再运行 `setup_nnunet.sh`。

## 0. 准备 nnU-Net workspace

```bash
bash code/binary/setup_nnunet.sh /path/to/nnunet_workspace
# 按输出设置：
export nnUNet_raw=/path/to/nnunet_workspace/raw
export nnUNet_preprocessed=/path/to/nnunet_workspace/preprocessed
export nnUNet_results=/path/to/nnunet_workspace/results
export nnUNet_extTrainer=<本仓库>/code/trainers
```

workspace 只含 Dataset504 的元数据与两套权重（binary500: checkpoint_best；binary1000: checkpoint_final），推理不需要原始训练数据。

## 1. 准备输入

```bash
python code/binary/prepare_inputs.py \
  --data-root /path/to/datasetB \
  --out /path/to/work/inputs
```

`datasetB` 结构要求：`site1/image/s1_imageNNN.nii.gz`、`site2/image/s2_imageNNN.nii.gz`。
输出：

```text
inputs/
├── site1/        <s1_labelNNN>_0000.nii.gz   (RAS)
├── site2_ras/    <s2_labelNNN>_0000.nii.gz   (RAS)
└── case_map.json
```

site2 原图为 LIA：这里保存 RAS 副本用于推理，同时把原 LIA 图像路径写入 `case_map.json`，供标签回映。

## 2. 五折推理

```bash
# site1 用 binary500
bash code/binary/run_predict.sh 500  work/inputs/site1      work/probs/site1_bin500  0

# site2 用 binary1000（官方 16-1209 分支）
bash code/binary/run_predict.sh 1000 work/inputs/site2_ras  work/probs/site2_bin1000 0

# 也可交叉：
# bash code/binary/run_predict.sh 1000 work/inputs/site1      work/probs/site1_bin1000  0
# bash code/binary/run_predict.sh 500  work/inputs/site2_ras  work/probs/site2_bin500   0
```

每个输出目录包含 5 折 `*.npz`（`--save_probabilities`）。

## 3. ccLR 生成左右标签

```bash
python code/binary/make_labels.py \
  --pred work/probs/site1_bin500 \
  --case-map work/inputs/case_map.json \
  --out work/labels_site1_bin500 \
  --sites site1

python code/binary/make_labels.py \
  --pred work/probs/site2_bin1000 \
  --case-map work/inputs/case_map.json \
  --out work/labels_site2_bin1000 \
  --sites site2
```

- 前景 = `argmax(prob) > 0`；26 连通域 ccLR，两个最大连通域质心 world-x 的均值作中线。
- site1 保留 RAS 几何；site2 最近邻回映到原 LIA 几何（`order=0`）。
- 输出 `out/site1/*.nii.gz` 或 `out/site2/*.nii.gz` 与 `manifest.json`。

## 4. 组装提交包

```bash
python code/binary/pack_submission.py \
  --site1 work/labels_site1_bin500/site1 \
  --site2 work/labels_site2_bin1000/site2 \
  --out work/16-xxxx.zip --check-masks
```

site1 也可以换成四模型融合的输出目录（文件名同为 `s1_labelNNN.nii.gz`），从而复现 16-1209 组合。

## 5. 官方评测

```bash
python "<官方评测代码>/hippo- evaluation.py" \
  --pred-dir work/zip_unpacked --gt-dir /path/to/datasetB \
  --output-dir work/eval --team-name my_submission
```

（`--pred-dir` 需含 `site1/label`、`site2/label`。）逐例明细为 `report_*_detail.csv`。

## 选型参考（官方测试集，官方评测代码 + 官方 GT）

| 组合 | 总体 Dice | 总体 HD95 | site1 Dice / HD95 |
|---|---|---|---|
| site1 binary500 + site2 binary1000 | 0.9327 | 1.0956 | 0.8849 / 1.2320 |
| site1 binary1000 + site2 binary1000 | 0.9329 | 1.0970 | 0.8858 / 1.2379 |
| site1 融合 + site2 binary1000（16-1209） | 0.9327 | 1.0985 | 0.8848 / 1.2439 |

详见包根 `README.md` 与 `results/official_scores.md`。
