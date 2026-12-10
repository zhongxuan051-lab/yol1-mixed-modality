# FDPN-DASI 跨尺度融合实验

分支 codex/experiment-fdpn-dasi 从原始混合基线 4c9418e 出发。采用本机包的
yolo11-FDPN-DASI.yaml 完整 Neck，类别数设为 1，使用 YOLO11n 的缩放配置。

无人机图像中的落水人员通常只覆盖少量像素。第 11 层和第 18 层都在 P4 尺度，
以 P4 特征生成门控，对空间对齐后的 P5、P3 特征逐组加权。第 11 层接收
Backbone 的 P5、P4、P3（10、6、4），第 18 层接收第一轮融合后的
P5、P4、P3（14、11、17）。按包内解析规则，两处 DASI 分别沿用前一层的
256 和 64 输出通道。原版 Detect 接收 24、18、21 层，步长为 8、16、32。
实验结果反映整套 Neck 的效果。

## 训练

    WANDB_MODE=online /home/ot/miniconda3/envs/zxenv/bin/python train.py

使用 data_mixed.yaml，640、batch=32、200 轮、AdamW、lr0=0.001、
seed=0、AMP 关闭、workers=6、GPU1，从模型 YAML 初始化。权重默认保存到
falling-detection2/yolo11-real-rgb-ir-mixed-fdpn-dasi-640/weights/best.pt。
复用既有的 Ray Tune 和 NumPy 兼容代码。

## 验证

    /home/ot/miniconda3/envs/zxenv/bin/python val.py

分别在 data_rgb.yaml 和 data.yaml 的 val 划分上比较 RGB 和真实 IR，
统一使用 640、batch=4、workers=0、GPU1。训练目录有数字后缀时，可用
--weights 指定对应的 best.pt。

falling-detection2/fdpn-dasi-validation/ 下的 comparison.md 和 comparison.csv
记录 mAP50、AP75、mAP50–95、Recall 及百分点变化。size_recall.md 按 640
输入上的真值框短边分组，按分数降序进行一对一 IoU≥0.50 匹配。每个模态
默认使用 216 个误检上限，表中记录实际误检数和置信度阈值。
重点比较 8–<16 px 组召回及两个模态的 mAP50–95。

## Git 离线导入

将 fdpn-dasi.bundle 传到服务器后，在主仓库执行以下命令。

    git bundle verify /path/to/fdpn-dasi.bundle
    git fetch /path/to/fdpn-dasi.bundle codex/experiment-fdpn-dasi:refs/remotes/offline/experiment-fdpn-dasi
    git worktree add -b codex/experiment-fdpn-dasi \
      /home/ot/Students/zx/yolo11-mixed-modality-fdpn-dasi \
      refs/remotes/offline/experiment-fdpn-dasi

在新目录执行训练和验证命令。
