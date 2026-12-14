# 环境说明

本目录提供三套环境的导出文件。**运行二值重构方法（binary500 / binary1000）不需要 U-Mamba 环境**；只有 site1 四模型融合里的 U-Mamba 成员需要 `umamba` 环境。

| 环境 | 平台 | Python | PyTorch / CUDA | nnU-Net | MONAI | 用途 |
|---|---|---|---|---|---|---|
| **Haima** | Windows 11 · RTX 3060 Laptop | 3.12.15 | 2.11.0+cu128 / CUDA 12.8 | 2.8.1 | 1.6.2 | 完整推理复现（111 例，与官方一致） |
| **isicdm-hippo** | Linux · RTX 4090 | 3.11.18 | 2.14.1+cu126 / CUDA 12.6 | 2.8.1 | 1.6.2 | 主训练/推理环境 |
| **umamba** | Linux · RTX 4090 | 3.10.22 | 2.0.1+cu118 / CUDA 11.8 | 2.1.1（U-Mamba fork） | 1.3.0 | 仅 site1 融合的 U-Mamba Bot400 成员 |

关键依赖：
- Haima：nibabel 5.4.2、numpy 2.5.2、scipy 1.18.1、scikit-image 0.26.0、SimpleITK 2.5.6
- isicdm-hippo：nibabel 5.5.0、numpy 2.4.6、scikit-image 0.26.0、SimpleITK 2.5.7
- umamba：`mamba-ssm==1.2.0`、`nnunetv2==2.1.1`（U-Mamba fork）、`torch==2.0.1+cu118`

## 文件

- `environment_haima.yml` / `requirements_haima.txt`（conda export + pip freeze）
- `environment_isicdm-hippo.yml`（主环境）
- `environment_umamba.yml`（U-Mamba 环境）
- `versions_haima.txt`（版本速查）

## 重建

```bash
# 推荐：Linux 主环境
conda env create -f env/environment_isicdm-hippo.yml

# U-Mamba 成员（仅 site1 融合需要）
conda env create -f env/environment_umamba.yml

# Windows 复现环境（YAML 含 Windows 专属包）
conda env create -f env/environment_haima.yml
```

## nnU-Net 环境变量

```bash
export nnUNet_raw=/path/to/nnunet_workspace/raw
export nnUNet_preprocessed=/path/to/nnunet_workspace/preprocessed
export nnUNet_results=/path/to/nnunet_workspace/results
export nnUNet_extTrainer=<repo>/code/trainers   # 加载 Binary500/Binary1000 自定义训练器
```

`code/binary/setup_nnunet.sh` 会生成一个只含 Dataset504 元数据与两套二值权重的 workspace，并打印上述 export。

## 资源

- 推理：单折显存 < 10 GB；五折顺序执行。RTX 3060 Laptop 单折单例冒烟约 80 秒（含启动/导出），五折整集 111 例需要数小时；RTX 4090 会明显更快。
- 训练（供参考）：单折约 15.6 GB 内存 + 8.3 GB 显存。
