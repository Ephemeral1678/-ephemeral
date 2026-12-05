# 改进：UA-CEM（不确定性感知的 CEM 规划）

## 动机

DINO-WM 的 CEM 规划默认世界模型可信，只最小化“预测特征与目标特征的距离”，不考虑预测不确定性。在分布外状态（遮挡、未见过的目标位置、薄物体接触）下，世界模型可能给出错误想象，规划器仍然自信地选动作。

## 方法

1. 训练 K 个动力学模型（共享冻结 DINOv2 编码器，只让动力学部分不同）。
2. 对候选动作序列，分别 rollout，得到 K 个最终特征。
3. 计算均值 μ 和方差 σ²。
4. CEM 代价：
   `J(a) = ||μ(a) − z_goal||² + λ · mean(σ²(a))`
5. 风险规避：在 top-M 候选中选方差最小的序列。
6. 自适应采样：精英方差高时增加 CEM 采样数/迭代，低时减少。

## 代码结构

```
04_improvement/
├── src/
│   ├── ensemble.py      # K 个动力学模型的训练/加载
│   ├── ua_cem.py        # 不确定性感知 CEM
│   ├── cost.py          # 距离 + 方差惩罚
│   ├── eval.py          # 成功率、规划时间、AUROC
│   └── utils.py
├── configs/             # 每个实验一个 yaml
├── scripts/             # 训练/评测/消融入口
├── patches/             # 官方代码 diff（如有）
├── runs/                # 每次实验输出
└── results/             # 汇总表、图
```

## 实验

- 基线：DINO-WM（K=1，λ=0）。
- 对照：集成均值（K=3，λ=0）、随机惩罚、MC dropout。
- 主方法：UA-CEM（K=3，λ>0，风险规避 + 自适应采样）。
- 指标：ID/OOD 成功率、规划时间、方差预测失败的 AUROC。
- 消融：K ∈ {1,3,5}、λ、风险规避开/关、自适应采样开/关。

## 结果约定

`runs/YYYYMMDD_pusht_ua-cem_k3_seed0/`，每个 run 保留配置文件、命令、日志、指标、commit。
最终表放 `results/tables/`，最终图放 `results/figures/`，报告用图复制到 `05_report/figures/`。
