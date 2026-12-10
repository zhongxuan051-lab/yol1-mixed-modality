# LSCSBD 共享卷积与分尺度 BN 检测头

分支 `codex/experiment-lscsbd` 从原始混合训练基线 `4c9418e` 出发。
使用本机包 `yolo11-LSCSBD.yaml`，类别数设为 1。第 23 层切换为
`Detect_LSCSBD`，输入来自第 16、19、22 层（P3、P4、P5），步长为 8、16、32。

三个尺度各自经过 3×3 Conv–BN–SiLU，将 64、128、256 通道投影到 64 通道，
再使用共享的普通 3×3 卷积、1×1 卷积、分类输出和回归输出。每个尺度
各有一组含两层的 BN，每次共享卷积后只调用当前尺度对应的一层 BN。
原包的 `self.separate_bn[j](...)` 改为按尺度和卷积索引取 `self.separate_bn[i][j]`。
这里的 BN 按 P3、P4、P5 划分。保留包内的分尺度回归 logits 缩放、
16-bin DFL 和分类偏置初值。与 LSCD 相比，整套检测头同时改变了归一化和
共享 3×3 卷积类型，结果应归于组合配置。

## 训练

```bash
WANDB_MODE=online /home/ot/miniconda3/envs/zxenv/bin/python train.py
```

沿用 `data_mixed.yaml`、单张三通道输入、640、batch=32、200 轮、
AdamW、lr0=0.001、seed=0、AMP 关闭、workers=6、GPU1，从 YAML 随机初始化。
权重默认保存在
`falling-detection2/yolo11-real-rgb-ir-mixed-lscsbd-640/weights/best.pt`。
分支继承已有的 NumPy 和 Ray Tune 接口兼容处理。

## 验证

```bash
/home/ot/miniconda3/envs/zxenv/bin/python val.py
```

在 `data_rgb.yaml`（RGB）和 `data.yaml`（真实 IR）的 val 划分上比较
基线、LSCD、LSCSBD 三个模型的 best.pt，统一 640、batch=4、workers=0、GPU1。
默认读取同级 `yolo11-mixed-modality-lscd` 工作目录里的 LSCD 权重，
保留原 LSCD 序列化类以便读取旧检查点。训练目录带数字后缀时，用
`--lscd-weights` 或 `--weights` 指定实际文件。可用 `--skip-lscd` 进行两模型验证。

`falling-detection2/lscsbd-validation/` 下的 `comparison.md` 与
`comparison.csv` 记录三个模型的 mAP50、AP75、mAP50–95、Recall 及
LSCSBD 相对基线和 LSCD 的百分点变化。
`size_recall.md` 按 640 输入上真值框的短边分组，以每图置信度降序和
一对一 IoU≥0.50 匹配计算召回。两种模态分别使用 216 个误检上限，
表中显示各模型实际误检数和置信度阈值。重点比较真实 IR 的
mAP50–95、Recall 和两种模态的 8–<16 px 组召回。

## Git 离线备用

将 `lscsbd.bundle` 传到服务器后，在主仓库执行：

```bash
git bundle verify /path/to/lscsbd.bundle
git fetch /path/to/lscsbd.bundle codex/experiment-lscsbd:refs/remotes/offline/experiment-lscsbd
git worktree add -b codex/experiment-lscsbd \
  /home/ot/Students/zx/yolo11-mixed-modality-lscsbd \
  refs/remotes/offline/experiment-lscsbd
```

进入新目录后执行训练命令。
