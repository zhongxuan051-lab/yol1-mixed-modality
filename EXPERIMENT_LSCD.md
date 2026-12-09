# LSCD 跨尺度共享检测头实验

分支 `codex/experiment-lscd` 从原始混合训练基线 `4c9418e` 出发。
沿用本机包的 `yolo11-LSCD.yaml`，类别数设为 1。第 23 层切换为
`Detect_LSCD`，输入仍来自第 16、19、22 层（P3、P4、P5），步长为 8、16、32。

各尺度独立使用 3×3 卷积将 64、128、256 通道的输入投影到 64 通道。
三个尺度共用后续 3×3 深度卷积、1×1 卷积以及分类和回归输出层。每个尺度
有一个独立可学习的回归 logits 缩放值，初始为 1。投影及特征卷积使用
包内的 16 组 GroupNorm 和 SiLU。DFL 使用 16 个 bins，沿用基线的解码、
损失、标签分配和 NMS。此轮结果反映整套检测头的效果。

## 训练

```bash
WANDB_MODE=online /home/ot/miniconda3/envs/zxenv/bin/python train.py
```

使用 `data_mixed.yaml`，640、batch=32、200 轮、AdamW、lr0=0.001、
seed=0、AMP 关闭、workers=6、GPU1，从 YAML 随机初始化。
权重默认保存在
`falling-detection2/yolo11-real-rgb-ir-mixed-lscd-640/weights/best.pt`。
复用 Stem-GN 分支中验证过的 Ray Tune 和 NumPy 接口兼容代码。

## 验证

```bash
/home/ot/miniconda3/envs/zxenv/bin/python val.py
```

分别在 `data_rgb.yaml`（RGB）和 `data.yaml`（真实 IR）的 val 划分上
比较基线与 LSCD 的 best.pt，统一使用 640、batch=4、workers=0、GPU1。
若训练目录带数字后缀，用 `--weights` 指定对应的 best.pt。

`falling-detection2/lscd-validation/` 中的 `comparison.md` 和
`comparison.csv` 记录 mAP50、AP75、mAP50–95、Recall 和百分点变化。
`size_recall.md` 按 640 输入上的真值框短边分组，使用每图置信度降序的
一对一 IoU≥0.50 匹配。默认每个模态的两模型均使用 216 个误检上限，
表中记录实际误检数和置信度阈值。重点比较 8–<16 px 组召回。

## Git 离线备用

将 `lscd.bundle` 传到服务器后，在主仓库执行：

```bash
git bundle verify /path/to/lscd.bundle
git fetch /path/to/lscd.bundle codex/experiment-lscd:refs/remotes/offline/experiment-lscd
git worktree add -b codex/experiment-lscd \
  /home/ot/Students/zx/yolo11-mixed-modality-lscd \
  refs/remotes/offline/experiment-lscd
```

进入新目录后执行训练命令。
