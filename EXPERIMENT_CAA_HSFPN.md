# CAA-HSFPN Neck 实验

分支 `codex/experiment-caa-hsfpn`，起点为原始混合训练基线 `4c9418e`。
使用本机包的完整 `yolo11-CAA-HSFPN.yaml`，将类别数改为单类 `nc=1`。
Backbone 第 0–10 层沿用基线。Neck 使用包里的自顶向下融合图，
包含五处 CAA_HSFPN（第 11、14、16、21、23 层），以及 1×1 投影、
转置卷积、逐元素相乘和相加。原 Neck 的自底向上聚合路径在此配置中省去。
Detect 取第 26、19、12 层的三个输出，步长分别为 8、16、32，nano 下均为 64 通道。

CAA_HSFPN 用 7×7 平均池化、两个 1×1 Conv，以及 1×11、11×1 深度卷积
提取邻域上下文，使用 Sigmoid 产生权重。第 11、14、21 层输出加权特征，
第 16、23 层提供融合权重。模块计算和 YAML 布局沿用本机包，无需额外依赖或 CUDA 编译。
结果记为整套 CAA-HSFPN Neck，单独判断 CAA 的贡献需要同 Neck 布局下的额外消融。
CAA 来源为 [PKINet（CVPR 2024）](https://openaccess.thecvf.com/content/CVPR2024/html/Cai_Poly_Kernel_Inception_Network_for_Remote_Sensing_Detection_CVPR_2024_paper.html)。

## 训练

```bash
WANDB_MODE=online python train.py
```

沿用混合数据 `data_mixed.yaml`、单张三通道输入、640、batch=32、200 轮、
AdamW、lr0=0.001、seed=0、AMP 关闭、workers=6、GPU1，从 YAML 初始化。
权重输出 `falling-detection2/yolo11-real-rgb-ir-mixed-caa-hsfpn-640/weights/best.pt`。
如训练目录带数字后缀，验证时用 `--weights` 指定实际文件。

## 验证

```bash
python val.py
```

比较原始基线和本实验的 best.pt。RGB 使用 `data_rgb.yaml`，真实 IR 使用
`data.yaml`，均为 split=val、640、batch=4、workers=0、GPU1。
在 `falling-detection2/caa-hsfpn-validation/` 保存：

- `comparison.md` 和 `comparison.csv` 记录 mAP50、AP75、mAP50–95、Recall 及各指标变化。
- `size_recall.md` 记录按 640 输入上真值框短边分组的召回，使用每图按置信度降序的
  一对一 IoU≥0.50 匹配。各模态默认的误检上限为 216，可分别用 `--fp-budget-rgb`、
  `--fp-budget-ir` 调整。表中同时记录两个模型的实际误检数和阈值。

重点看 8–<16 px 的召回与两种模态的整体 mAP50–95。

## Git 离线备用

将 `caa-hsfpn.bundle` 传到服务器后，在主仓库执行：

```bash
git bundle verify /path/to/caa-hsfpn.bundle
git fetch /path/to/caa-hsfpn.bundle codex/experiment-caa-hsfpn:refs/remotes/offline/experiment-caa-hsfpn
git worktree add -b codex/experiment-caa-hsfpn \
  /home/ot/Students/zx/yolo11-mixed-modality-caa-hsfpn \
  refs/remotes/offline/experiment-caa-hsfpn
```

进入新目录后执行训练命令。
