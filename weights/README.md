# 权重目录（占位）

本仓库不包含模型权重文件。请将权重按下列结构放到本目录；没有权重时此目录只有本说明文件。

```text
weights/
├── binary1000/fold_0..4/checkpoint_final.pth   # 5，主模型（1000ep）
└── binary500/fold_0..4/checkpoint_best.pth     # 5，1000ep 续训的初始化权重
```

- 推理使用 `binary1000` 五折权重（`checkpoint_final.pth`）。
- `binary500` 为 binary1000 的 500ep 预热权重（也可用于 500ep 对照推理）。
