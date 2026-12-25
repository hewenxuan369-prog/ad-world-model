# 项目三：多车轨迹预测与轻量 BEV 世界模型（PyTorch）

面向自动驾驶仿真 / 世界模型岗位的练手项目：用 `highway-env` 生成多车交互数据，
在 PyTorch 里实现 **① 多智能体轨迹预测**（GRU 单智能体基线 vs 多车交互 Transformer）
和 **② 轻量 BEV 世界模型**（卷积自编码器 + GRU 潜空间动力学，8 步闭环 rollout），
并补齐评估脚本、基线、错误分析与图表。

> 数据来自纯仿真（IDM/MOBIL 跟驰换道模型），结论只在“简化高速场景”内成立；
> 指标量级（亚米级）不代表真实路测，详见文末「局限」。

## 1. 一页速览

| 模块 | 做了什么 | 关键结果（held-out test，按 episode 划分） |
|---|---|---|
| 数据管线 | 400 回合 × 80 步 × 23 车 × 2 Hz，共 736,000 车·步；自车也由 IDM 驾驶 | 轨迹窗口 12,400 个 / 285,200 个“车-窗”样本；BEV 窗口 9,200 个 |
| ① 轨迹预测 | 8 步（4 s）历史 → 12 步（6 s）未来；CP / CV 基线、GRU、Social Transformer（101,688 参数） | 测试集 28,520 样本：CV ADE 4.458 m → GRU 0.218 m → Transformer **0.115 m**（FDE 8.155 → 0.252 m）；Transformer 相对 GRU 显著（配对 t=-52.2） |
| ② 世界模型 | 18×96 自车中心 BEV 占用+速度栅格；ConvAE（z=64）+ GRU 潜空间动力学 8 步闭环 rollout | AE 重建 IoU 0.999；世界模型 8 步平均 IoU **0.742**（静止重复 0.623 / 潜空间线性外推 0.662）；4 s 时 IoU 0.621（静止 0.493） |
| 评估与可视化 | 误差随步长、交互强度分组、显著检验、IoU/精确率/召回率、闭环样例、训练曲线 | `outputs/` 下 JSON/CSV/PNG，实验报告 `自动驾驶轨迹预测与BEV世界模型_实验报告.pdf` |

## 2. 与岗位 JD 的对应

| JD 职责 / 要求（奔驰 AD ML / World Model 实习） | 本项目对应 |
|---|---|
| 30% 处理大规模驾驶日志与仿真数据，建训练/评估数据管线 | `src/collect_data.py`（多进程采集 73.6 万车·步）、`src/build_traj_dataset.py`（滑窗 + 目标中心坐标系）、`src/dataset.py`（轨迹 / BEV 两套 Dataset） |
| 30% 训练并评估交通场景演化的序列预测 / 生成模型 | `src/models.py`：GRU 残差预测、多车交互 Transformer（per-agent GRU tokenizer + agent 维度自注意力 + 轨迹头）；`src/train_traj.py`；`src/eval_traj.py` |
| 30% 世界模型与规划 / 场景 rollout / 闭环仿真 / 行为评估结合 | ConvAE + GRU 潜空间动力学，上下文 4 帧 → 自回归 rollout 8 帧（4 s），闭环（预测回灌）评估 |
| 10% 写评估脚本与可视化工具（预测质量、rollout 稳定性、规划指标） | `eval_traj.py`、`eval_world.py`（IoU / 精确率 / 召回率 / 潜空间 MSE / 占用率比）、`figs_traj.py`、`figs_wm.py` |
| 精通 Python / PyTorch；序列建模、表征学习 | 全部 PyTorch 2.9（CUDA，RTX 5070 Ti Laptop），自定义 Dataset / 训练循环 / 残差基线 |
| 加分：Transformer 世界模型、BEV/occupancy、闭环仿真、大规模数据处理、可视化 | 命中 Transformer、BEV occupancy、latent rollout 闭环、AE 表征、可视化 |

## 3. 目录结构

```
03_ad_world_model/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ config.py              # 全部超参与路径（自车 BEV、窗口长度、训练参数）
│  ├─ collect_data.py        # highway-env 多进程采集 400 回合（自车换成 IDM 驾驶）
│  ├─ build_traj_dataset.py  # 轨迹滑窗 -> data/traj_windows.npz / traj_samples.npz
│  ├─ dataset.py             # TrajDataset / WMWorldDataset / BEVFrameDataset / render_bev
│  ├─ models.py              # GRUPredictor / SocialTransformer / ConvAE / LatentDynamics
│  ├─ train_traj.py          # GRU 与 Transformer 的残差训练（CV 基线之上）
│  ├─ train_world.py         # AE → 潜变量 → GRU 动力学（--stage ae|latents|dyn|all）
│  ├─ eval_traj.py           # 测试集 ADE/FDE、分步长/分交互、配对检验
│  ├─ eval_world.py          # 闭环 rollout：IoU/精确率/召回率/潜空间 MSE vs 基线
│  ├─ figs_traj.py           # 图 1–4
│  ├─ figs_wm.py             # 图 5–7
│  └─ make_report.py         # 生成 report.html（数据来自 outputs/*.json）
├─ data/
│  ├─ raw/episodes/ep_XXXX.npz   # 400 个回合的车辆状态（T×N×6）
│  ├─ traj_windows.npz / traj_samples.npz
│  └─ wm_latents_{train,val,test}.npz
└─ outputs/
   ├─ checkpoints/          # traj_gru.pt / traj_transformer.pt / wm_ae.pt / wm_dyn.pt
   ├─ figs/fig1..fig7*.png
   ├─ traj_eval.json / traj_error_by_horizon.csv / traj_by_interaction.csv
   ├─ wm_eval.json / wm_iou_by_horizon.csv / wm_example_best.npz
   └─ *.json / *.txt       # 训练历史
```

## 4. 快速复现

```bash
# Python 3.13, Windows/Linux 均可；PyTorch 2.9.1+cu128（RTX 50 系必须 cu128 轮子）
pip install -r requirements.txt        # torch 建议按 https://pytorch.org 对应 CUDA 版本安装
python src/collect_data.py             # 约 1.5 分钟（12 进程）
python src/build_traj_dataset.py       # 约 5 秒，生成 12,400 窗口 / 285,200 样本
python src/train_traj.py --model gru --epochs 30 --train_n 80000
python src/train_traj.py --model transformer --epochs 30 --train_n 80000
python src/eval_traj.py && python src/figs_traj.py
python src/train_world.py --stage all  # AE 25 epoch → 潜变量 → GRU 动力学 150 epoch
python src/eval_world.py && python src/figs_wm.py
python src/make_report.py && <Edge/Chrome> --headless --print-to-pdf … report.html
```

单卡（RTX 5070 Ti Laptop，12 GB）全部训练约 15 分钟。

## 5. 数据与任务定义

**数据采集**（`collect_data.py`）
- 环境：`highway-v0`，4 车道，22 辆 IDM/MOBIL 交通车；**自车也替换为 IDM 车辆**（否则 RL 控车容易碰撞、回合提前终止，见 `data/raw/meta.json`：400/400 回合跑满 80 步、0 碰撞）。
- 采样频率 2 Hz（`policy_frequency=2`，步长 0.5 s），每回合 80 步 = 40 s；400 个随机种子回合，按回合划分 320 / 40 / 40（train / val / test），避免窗口泄漏。
- 每步记录全部车辆：`x, y, vx, vy, heading, is_ego`；每步 23 辆车 → 736,000 车·步。

**任务 ①：轨迹预测**
- 滑窗 20 步（4 s 历史 + 6 s 未来），步长 2 步（1 s）；窗口内全程存在的车辆都作为预测目标 → 12,400 窗口、285,200 个样本（train 228,160 / val 28,520 / test 28,520）。
- 目标车中心坐标系：以目标车最后历史时刻的位置为原点、车头方向为 x 轴；所有邻车与未来真值都在同一坐标系下，预测值直接是目标车未来 12 个位置（单位：米）。
- 基线：CP（静止在原点）；CV（按最后时刻速度恒速外推）。模型均预测“相对 CV 的残差”。

**任务 ②：BEV 世界模型**
- 自车中心 BEV：纵向 x ∈ [-16, 80] m，横向 y ∈ [-2, 16] m（覆盖 4 条 4 m 车道），1 m/格 → 18×96 栅格；通道 = 占用（车辆足迹 5×3 格）+ 速度/30 m·s⁻¹。
- 窗口 12 帧（前 4 帧给模型，后 8 帧预测，跨 4 s），每 3 步（1.5 s）取一个窗口：train 7,360 / val 920 / test 920 个窗口。

## 6. 模型与训练

**轨迹预测**
- `GRUPredictor`：单智能体 GRU(4→64)，输出 12×2 残差；19,160 参数。
- `SocialTransformer`：每个智能体历史（8×4）经 MLP+GRU 编码为 token，叠加末位置嵌入（2→64），目标车放第 0 位，2 层 4 头 TransformerEncoder（d=64，FFN=128）做智能体间交互，取第 0 个 token 输出 12×2 残差；101,688 参数。
- 损失 MSE，AdamW（lr 1e-3，cosine，wd 1e-4），30 epoch，batch 256，梯度裁剪 1.0；以验证集 ADE 早停保存。

**世界模型**
- `ConvAE`：2 通道 18×96 → 4 层 stride-2 卷积（16/32/64/64 通道）→ 展平 1,152 → z∈R^64；解码对称转置卷积并裁回 18×96；267,202 参数。损失 BCE（占用）+ L1（速度），25 epoch。
- `LatentDynamics`：冻结 AE，编码 12 帧得潜变量序列；GRUCell（输入 64，隐状态 128）在 4 帧上下文上 warm-up，之后自回归 8 步：`ẑ_{t+1} = z_t + MLP(h_t)`，`h_{t+1} = GRUCell(ẑ_{t+1}, h_t)`（预测回灌，闭环）；损失为 8 步潜空间 MSE，150 epoch。

## 7. 结果

### 7.1 轨迹预测（test，28,520 样本，预测 6 s）

| 模型 | ADE (m) | FDE (m) | ADE 中位 | FDE 中位 |
|---|---|---|---|---|
| CP 静止 | 64.03 | 118.33 | 64.00 | 118.20 |
| CV 恒速 | 4.458 | 8.155 | 4.540 | 8.349 |
| GRU 单智能体 | 0.218 | 0.511 | 0.075 | 0.189 |
| **Social Transformer** | **0.115** | **0.252** | **0.043** | **0.095** |

- 相对 CV：GRU −95.1%，Transformer −97.4% ADE；Transformer vs GRU 每样本 ADE 平均再降 0.102 m，配对 t = −52.2，p < 1e-300。
- 随步长：Transformer 在第 1 步 0.0166 m → 第 12 步 0.252 m；GRU 0.0108 → 0.511 m（图 1，`traj_error_by_horizon.csv`）。
- 交互强度分组（40 m 内邻车数，图 2、`traj_by_interaction.csv`）：
  - 0 辆（n=53）：GRU 0.086 m 优于 Transformer 0.181 m；
  - 1–2 辆（n=5,051）：0.263 → 0.166 m；3–5 辆（n=23,267）：0.209 → 0.104 m；6+ 辆（n=149）：0.111 → 0.083 m。
  - 解释：无邻车时单智能体模型已够用，交互注意力反而多引入噪声；有邻车时交互建模把误差压掉 37%–50%。
- 残差训练的价值：直接预测绝对位置时（未采用）GRU 首轮 ADE 约 60 m；改为 CV 残差后首轮即 0.54 m → 收敛到 0.12–0.22 m；说明模型主要在学“速度/车距的微调与换道”。

### 7.2 世界模型（test，920 窗口 = 7,360 个未来帧）

| 方法 | 平均 IoU | IoU@0.5 s | IoU@4 s | 精确率 | 召回率 |
|---|---|---|---|---|---|
| 静止重复（最后一帧上下文） | 0.623 | 0.850 | 0.493 | 0.735 | 0.721 |
| 潜空间线性外推（用 2 帧上下文潜变量） | 0.662 | 0.885 | 0.494 | 0.752 | 0.774 |
| **世界模型（GRU 闭环 rollout）** | **0.742** | **0.900** | **0.621** | **0.845** | **0.821** |
| AE 重建上界（真实未来帧编码再解码） | 0.999 | 0.999 | 0.998 | 0.999 | 0.999 |

- 潜空间 MSE：GRU 0.520 vs 线性外推 5.19；AE 重建上界 IoU 0.999 → 64 维隐变量几乎无损，IoU 差距主要来自动力学预测而非解码器。
- rollout 保持率（IoU@4 s / IoU@0.5 s）：世界模型 0.690 > 静止 0.579 ≈ 线性外推 0.558。
- 占用率比（预测车格 / 真实车格）：世界模型 1.00 → 0.93（4 s），略偏保守；静止重复 0.99 → 0.98 但它是“原地不动”的假象。
- 精确率/召回率（图 5 右）：世界模型 0.845 / 0.821，明显高于静止基线（0.735 / 0.721）——既少误报也少漏报。

## 8. 局限（面试必被问，主动说）

1. **仿真简单**：单一直道、IDM/MOBIL 交通流、无遮挡、无多模态行为；亚米级 ADE 是沙盒特性（真实 NuScenes/Waymo 上 ADE 通常 1–2 m 量级且有多模态）。
2. **BEV 分辨率 1 m、范围 96×18 m**，车辆用 5×3 格块表示，没有朝向/类别通道；未做 BEV 语义分割或 occupancy flow。
3. **无规划器闭环**：目前闭环只到“预测回灌的 rollout 稳定性”，还没有把世界模型接入 MPC/IDM 规划器做“预测—决策—再预测”的完整闭环，也没有 CARLA/nuScenes。
4. **数据规模**：73.6 万车·步、12,400 窗口是“小研究”量级（10 分钟仿真）；JD 的“大规模驾驶日志”在真实体量上还需 HDF5/WebDataset 等工程化。
5. **基线/统计**：测试样本来自同一仿真器分布，指标只在一个 seed 集合上评估；未做多种子置信区间（但划分按回合，无窗口泄漏）。

## 9. 下一步（补这四样就可讲成“研究级”）

1. 接入 **CARLA** 或 **NuScenes mini**：把 BEV 占用预测换到真实数据（保留当前训练/评估框架）。
2. **多模态轨迹**：把 MSE 换成 min-over-k（k=3/6）联合损失或加离散行为头，让模型学变道/刹车等意图。
3. **规划闭环**：用世界模型 rollout 一块安全走廊（占用概率），接一个简单的候选轨迹打分器，测算碰撞率/舒适度。
4. **模型优化**：量化/蒸馏到 2× 实时，或在 GPU 上做 `torch.compile` / mixed precision 计时表（JD 提到 model optimization）。

## 10. 文件与数字索引

- 轨迹预测：`outputs/traj_eval.json`、`outputs/traj_error_by_horizon.csv`、`outputs/traj_by_interaction.csv`、`outputs/figs/fig1–fig4`。
- 世界模型：`outputs/wm_eval.json`、`outputs/wm_iou_by_horizon.csv`、`outputs/wm_example_best.npz`、`outputs/figs/fig5–fig7`。
- 数据：`data/raw/meta.json`、`data/traj_dataset_info.json`、`data/wm_latents_info.json`。
- 报告：`自动驾驶轨迹预测与BEV世界模型_实验报告.pdf`（7 页，自动由 `src/make_report.py` 生成）。
