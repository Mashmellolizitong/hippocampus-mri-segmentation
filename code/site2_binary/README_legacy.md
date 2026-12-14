# 原始提交脚本（留档）

本目录的 `bin1000_run.sh`、`make_bin1000_submission.py`、`make_bin500_submission.py`、`run_bin500_*.sh` 是比赛期间的原始脚本，保留了当时的打包逻辑，供对照留档。

**推荐使用 `code/binary/` 的通用管线**（`prepare_inputs.py` → `run_predict.sh` → `make_labels.py` → `pack_submission.py`），它支持 site1/site2 × binary500/1000 的任意组合，路径可移植。

原始脚本要点：
- site2 binary500：五折 `checkpoint_best.pth`；site2 binary1000：五折 `checkpoint_final.pth`。
- 原始 `make_bin*_submission.py` 从既有提交包拷贝 site1 融合标签，仅打包 site2 二值标签；新管线不这样做，site1 可由二值管线或融合管线独立生成。
- 脚本中的 `SRC_ZIP`、`SITE2_RAS` 等路径为占位符 `/path/to/workspace/...`，需按本机数据修改。
