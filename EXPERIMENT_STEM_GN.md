# Stem-GN 浅层归一化实验

分支 `codex/experiment-stem-gn` 从原始混合训练基线 `4c9418e` 出发。
将 YOLO11n Backbone 第 0、1 层的 BatchNorm 替换为 4 组 GroupNorm。
两层输出分别为 16、32 通道，每组 4、8 通道。卷积、步长、SiLU、
归一化的 epsilon（0.001）及可学习的缩放与偏移配置沿用基线。
模型参数量与基线均为 2,590,035。GN 在每张图内计算分组统计，
用 RGB 或真实 IR 单图输入即可，无需模态标签或额外依赖。
推理时保留这两处 GN，其他原生 Conv–BN 仍走常规融合。

本实验检验修改浅层归一化方式能否改善 RGB 和真实 IR 混合训练的检测结果。
不叠加 ADown 或 LaSEA。GroupNorm 来源为
[Wu 和 He，ECCV 2018](https://arxiv.org/abs/1803.08494)。

## 训练

```bash
WANDB_MODE=online /home/ot/miniconda3/envs/zxenv/bin/python train.py
```

使用 `data_mixed.yaml`，640、batch=32、200 轮、AdamW、lr0=0.001、
seed=0、AMP 关闭、workers=6、GPU1，从 YAML 随机初始化。
权重默认保存在
`falling-detection2/yolo11-real-rgb-ir-mixed-stem-gn-640/weights/best.pt`。

验证的 AP 积分兼容新旧 NumPy，使用相同的插值和梯形积分。
Ray Tune 回调兼容 `get_session` 和 `_get_session`，仅在有 Ray 会话时上报。

## 验证

```bash
/home/ot/miniconda3/envs/zxenv/bin/python val.py
```

基线和 Stem-GN 分别在 `data_rgb.yaml`（RGB）和 `data.yaml`（真实 IR）上验证。
统一 split=val、640、batch=4、workers=0、GPU1。如训练目录增加数字后缀，
用 `--weights` 指定对应的 best.pt。

输出到 `falling-detection2/stem-gn-validation/`。常规表包含 mAP50、AP75、
mAP50–95、Recall 和百分点变化。尺寸分组表使用每图置信度降序、一对一
IoU≥0.50 匹配，按 640 输入上的目标短边分组。同一模态的两模型默认都使用
216 个误检上限，并记录实际误检数和阈值。重点看两种模态的 mAP50–95 与
8–<16 px 组召回。

## Git 离线备用

将 `stem-gn.bundle` 传到服务器后，在主仓库执行：

```bash
git bundle verify /path/to/stem-gn.bundle
git fetch /path/to/stem-gn.bundle codex/experiment-stem-gn:refs/remotes/offline/experiment-stem-gn
git worktree add -b codex/experiment-stem-gn \
  /home/ot/Students/zx/yolo11-mixed-modality-stem-gn \
  refs/remotes/offline/experiment-stem-gn
```

进入新目录后执行训练命令。
