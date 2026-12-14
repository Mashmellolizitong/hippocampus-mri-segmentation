# 权重目录（占位）

本仓库不包含模型权重文件。请将权重按下列结构放到本目录；没有权重时此目录只有本说明文件。

```text
weights/
├── binary500/fold_0..4/checkpoint_best.pth
├── binary1000/fold_0..4/checkpoint_final.pth
├── site1_501/fold_0..4/checkpoint_best.pth
├── site1_502/fold_0..4/checkpoint_best.pth
├── site1_segresnetds/fold_0..4/best_model.pt
└── site1_umamba/fold_0..4/checkpoint_best.pth
```

- 二值管线只需要 `binary500` / `binary1000`。
- 四模型融合需要全部六组 + U-Mamba 环境。
