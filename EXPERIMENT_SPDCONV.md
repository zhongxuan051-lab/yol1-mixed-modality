# SPDConv 下采样实验

分支 codex/experiment-spdconv 从原始混合基线 4c9418e 出发。采用本机包的
yolo11-SPDConv.yaml，类别数设为 1，使用 YOLO11n 的缩放配置。

按包内配置，将 Backbone 的第 1、3、5、7 层和 Neck 的第 17、20 层的
步长 2 卷积换成 SPDConv。模块将 2×2 邻域的四个位置重排到通道维度，
再用步长 1 的 3×3 卷积融合。首层卷积、特征融合连接和 P3/P4/P5 检测头
沿用基线，Detect 接收第 16、19、22 层。

SPDConv 原论文 [No More Strided Convolutions or Pooling](https://arxiv.org/abs/2208.03641)。

## 训练

    WANDB_MODE=online /home/ot/miniconda3/envs/zxenv/bin/python train.py

使用 data_mixed.yaml，640、batch=32、200 轮、AdamW、lr0=0.001、
seed=0、AMP 关闭、workers=6、GPU1，从模型 YAML 初始化。权重默认保存到
falling-detection2/yolo11-real-rgb-ir-mixed-spdconv-640/weights/best.pt。

## 验证

    /home/ot/miniconda3/envs/zxenv/bin/python val.py

分别在 data_rgb.yaml 和 data.yaml 的 val 划分上比较 RGB 和真实 IR，
统一使用 640、batch=4、workers=0、GPU1。训练目录有数字后缀时，可用
--weights 指定对应的 best.pt。

falling-detection2/spdconv-validation/ 下的 comparison.md 和 comparison.csv
记录 mAP50、AP75、mAP50–95、Recall 及百分点变化。size_recall.md 按 640
输入上的真值框短边分组，以分数降序进行一对一 IoU≥0.50 匹配。每个模态
默认使用 216 个误检上限，同时记录实际误检数和置信度阈值。
重点比较 RGB 8–<16 px 组召回及两个模态的 mAP50–95。

## Git 离线导入

将 spdconv.bundle 传到服务器后，在主仓库执行以下命令。

    git bundle verify /path/to/spdconv.bundle
    git fetch /path/to/spdconv.bundle codex/experiment-spdconv:refs/remotes/offline/experiment-spdconv
    git worktree add -b codex/experiment-spdconv \
      /home/ot/Students/zx/yolo11-mixed-modality-spdconv \
      refs/remotes/offline/experiment-spdconv

在该目录执行训练和验证命令。
