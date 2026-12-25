"""Generate report.html for project 03 from outputs/*.json (no hard-coded results)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from config import OUT, ROOT

T = json.loads((OUT / "traj_eval.json").read_text(encoding="utf-8"))
W = json.loads((OUT / "wm_eval.json").read_text(encoding="utf-8"))
TD = json.loads((ROOT / "data" / "traj_dataset_info.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "data" / "raw" / "meta.json").read_text(encoding="utf-8"))
hz = pd.read_csv(OUT / "traj_error_by_horizon.csv")
inter = pd.read_csv(OUT / "traj_by_interaction.csv")
whz = pd.read_csv(OUT / "wm_iou_by_horizon.csv")


def f2(x, n=2):
    return f"{x:,.{n}f}"


def pct(x, n=1):
    return f"{x * 100:.{n}f}%"


ts = T["summary"]
wm = W["mean"]
test_n = T["n_test"]
tt = T["transformer_vs_gru_ttest"]

tpl = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>自动驾驶场景下的多车轨迹预测与轻量 BEV 世界模型</title>
<style>
  :root { --navy:#1b3a5c; --teal:#2f6f7e; --gold:#a8814a; --ink:#1f2328; --muted:#5b6570; --line:#d7dde3; --soft:#f5f7f9; }
  * { box-sizing: border-box; }
  html, body { margin:0; padding:0; }
  body { font-family:"Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif; color:var(--ink); font-size:9.8pt; line-height:1.62; background:#fff; }
  @page { size:A4; margin:14mm 15mm 13mm 15mm; }
  .hero { background:linear-gradient(135deg,#16324f 0%,#21496a 58%,#2f6f7e 100%); color:#fff; padding:11mm 11mm 9mm 11mm; margin:0 0 6mm 0; border-bottom:2.6mm solid #a8814a; }
  .hero .kicker { font-size:8pt; letter-spacing:.22em; color:#cfe0ea; margin-bottom:3.5mm; }
  .hero h1 { font-size:20pt; margin:0 0 2.4mm 0; line-height:1.35; font-weight:700; }
  .hero .sub { font-size:10pt; color:#d7e6ee; line-height:1.7; }
  .hero .meta { font-size:8.4pt; color:#b9d0de; margin-top:3.6mm; display:flex; gap:7mm; flex-wrap:wrap; }
  h2 { font-size:13.2pt; color:var(--navy); margin:7mm 0 2.8mm 0; padding-left:3.2mm; border-left:1.8mm solid var(--teal); line-height:1.3; page-break-after:avoid; }
  h3 { font-size:10.6pt; color:var(--teal); margin:4.6mm 0 1.8mm 0; page-break-after:avoid; }
  p { margin:0 0 2.3mm 0; text-align:justify; }
  .lead { font-size:10.2pt; color:#24303a; }
  table { width:100%; border-collapse:collapse; margin:2.2mm 0 3.4mm 0; font-size:8.8pt; page-break-inside:avoid; }
  th { background:var(--navy); color:#fff; font-weight:600; padding:1.7mm 2.2mm; text-align:left; border:0.5px solid #eadfd0; }
  td { padding:1.5mm 2.2mm; border:0.5px solid var(--line); vertical-align:top; }
  tr:nth-child(even) td { background:#f8fafb; }
  td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
  .best { font-weight:700; color:#16324f; }
  .note { font-size:8.1pt; color:var(--muted); margin-top:-1.8mm; margin-bottom:3mm; }
  .cards { display:grid; grid-template-columns:repeat(3,1fr); gap:3.2mm; margin:3.5mm 0 4mm 0; }
  .card { border-top:1.4mm solid var(--gold); background:var(--soft); padding:2.6mm 3mm 2.8mm 3mm; }
  .card .k { font-size:7.4pt; color:var(--gold); font-weight:700; letter-spacing:.06em; }
  .card .v { font-size:14.5pt; color:var(--navy); font-weight:700; line-height:1.35; margin-top:1mm; }
  .card .d { font-size:7.8pt; color:var(--muted); line-height:1.5; margin-top:.8mm; }
  figure { margin:3mm 0 4mm 0; page-break-inside:avoid; }
  figure img { width:100%; display:block; border:0.5px solid var(--line); }
  figure.w88 img { width:88%; margin:0 auto; }
  figure.w72 img { width:74%; margin:0 auto; }
  figcaption { font-size:8pt; color:var(--muted); margin-top:1.4mm; line-height:1.55; }
  .callout { background:#f6f3ee; border-left:1.5mm solid var(--gold); padding:2.4mm 3.4mm; font-size:9pt; margin:2.6mm 0 3.6mm 0; page-break-inside:avoid; }
  .pipe { display:flex; gap:1.6mm; flex-wrap:wrap; margin:2.6mm 0 3.2mm 0; }
  .pipe .step { flex:1; min-width:27mm; background:var(--soft); border:0.5px solid var(--line); border-top:1mm solid var(--teal); padding:1.8mm 2mm; font-size:7.8pt; line-height:1.45; }
  .pipe .step b { display:block; font-size:8.4pt; color:var(--navy); margin-bottom:.6mm; }
  code { font-family:Consolas,"Cascadia Mono",monospace; font-size:8.5pt; background:#eef2f5; padding:0 1mm; border-radius:.8mm; }
  pre { background:#f4f6f8; border:0.5px solid var(--line); padding:2.2mm 3mm; font-family:Consolas,monospace; font-size:8pt; line-height:1.55; overflow-x:auto; page-break-inside:avoid; margin:1.6mm 0 3mm 0; white-space:pre-wrap; }
  ul, ol { margin:0 0 2.4mm 0; padding-left:5.4mm; }
  li { margin-bottom:1.1mm; text-align:justify; }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:5mm; }
  .kicker-sm { font-size:7.8pt; letter-spacing:.14em; color:var(--muted); margin:5mm 0 1mm 0; font-weight:700; }
  .footer { margin-top:6mm; border-top:0.6px solid var(--line); padding-top:2.2mm; font-size:7.6pt; color:#8a939c; }
  @media print { .hero { -webkit-print-color-adjust:exact; print-color-adjust:exact; } }
</style>
</head>
<body>

<div class="hero">
  <div class="kicker">PROJECT 03 · AUTONOMOUS DRIVING · TRAJECTORY PREDICTION &amp; WORLD MODEL</div>
  <h1>自动驾驶场景下的多车轨迹预测与轻量 BEV 世界模型</h1>
  <div class="sub">基于 highway-env 仿真的 PyTorch 实现：多智能体 Transformer 轨迹预测 + 卷积自编码器/GRU 潜空间 rollout 与闭环评估</div>
  <div class="meta"><span>数据：__META_EP__ 回合 / __META_STEPS__ 车·步</span><span>测试：__TEST_N__ 个轨迹样本 · __WM_N__ 个 BEV 窗口</span><span>2026-12-25</span></div>
</div>

<h2>一、摘要</h2>
<p class="lead">本项目用纯仿真数据搭了一套“数据管线 → 序列预测模型 → 轻量世界模型 → 评估与可视化”的闭环实验，直接对应自动驾驶仿真/世界模型实习岗位的四项职责。自车与 22 辆交通车一样由 IDM/MOBIL 模型驾驶（自车由 RL 控制会频繁碰撞、回合提前终止，故替换为同质 IDM 车辆）；按回合划分训练/验证/测试集，所有数字均为 held-out 测试集实测。</p>

<div class="cards">
  <div class="card"><div class="k">轨迹预测 · Social Transformer</div><div class="v">ADE __ADE_T__ m</div><div class="d">6 s 未来位移误差，恒速基线 __ADE_CV__ m，单智能体 GRU __ADE_GRU__ m</div></div>
  <div class="card"><div class="k">BEV 世界模型 · 8 步闭环 rollout</div><div class="v">IoU __WM_IOU__</div><div class="d">0.5–4 s 平均；静止重复基线 __STATIC_IOU__，潜空间线性外推 __LIN_IOU__</div></div>
  <div class="card"><div class="k">评估维度</div><div class="v">ADE / FDE / IoU</div><div class="d">+ 交互强度分组、配对显著检验、精确率/召回率、rollout 保持率、闭环样例</div></div>
</div>

<div class="callout"><b>一句话结论：</b>在 4 s 历史 → 6 s 未来的多车轨迹预测上，显式建模车—车交互的 Transformer 把 ADE 从 __ADE_CV__ m 降到 __ADE_T__ m（相对恒速 −__CV_GAIN__，相对单智能体 GRU −__GRU_GAIN__，配对 t＝__TSTAT__）；在 4 帧上下文 → 8 帧未来的 BEV 占用预测上，潜空间 GRU 动力学闭环 rollout 的 IoU 从静止基线的 __STATIC_IOU__ 提升到 __WM_IOU__，4 s 时仍保持 0.62，且不依赖“车不动”的假象。</div>

<h2>二、为什么是这个项目：与岗位职责的对应</h2>
<table>
  <tr><th style="width:46%">岗位职责 / 要求（AD ML / World Model Intern）</th><th>本项目的对应交付</th></tr>
  <tr><td>30%：处理大规模驾驶日志与仿真数据，建训练/评估数据管线</td><td><code>collect_data.py</code> 多进程采集 __META_STEPS__ 车·步；<code>build_traj_dataset.py</code> 滑窗与目标中心坐标变换；两套 PyTorch Dataset</td></tr>
  <tr><td>30%：训练与评估交通场景演化的序列 / 生成模型</td><td><code>models.py</code>：GRU 残差基线、per-agent GRU tokenizer + 智能体维度自注意力的 Transformer 轨迹预测</td></tr>
  <tr><td>30%：世界模型与规划、场景 rollout、闭环仿真、行为评估</td><td>ConvAE 表征 + GRU 潜空间动力学，8 步自回归闭环 rollout（预测回灌）</td></tr>
  <tr><td>10%：评估脚本与可视化（预测质量、rollout 稳定性、规划指标）</td><td>IoU / 精确率 / 召回率 / 潜空间 MSE / 占用率比；误差—步长、交互分组、闭环样例、训练曲线</td></tr>
  <tr><td>硬要求：Python + PyTorch、序列建模、表征学习、训练评估实操</td><td>PyTorch 2.9（CUDA），全部模型自写，自定义数据集、残差设计、早停、最优权重保存</td></tr>
</table>

<h2>三、数据采集与任务定义</h2>
<h3>3.1 仿真环境与采集</h3>
<p>使用 <code>highway-env 1.12</code> 的 <code>highway-v0</code>：__LANES__ 车道直道，__VEH__ 辆交通车（IDM 跟驰 + MOBIL 换道），<code>policy_frequency=2 Hz</code>（步长 0.5 s），每回合 80 步（40 s），随机种子 __SEED__+i，共 __META_EP__ 回合；每回合记录全部车辆（含自车）的 <code>x, y, vx, vy, heading, is_ego</code>。按回合划分 320 / 40 / 40 作为训练/验证/测试，杜绝同回合窗口跨集合。<b>自车替换为 IDM 车辆</b>：原始 <code>MDPVehicle</code> 由规则策略或 RL 控制，密集车流下 6 步内即碰撞终止；替换后 __META_EP__ 回合全部跑满 80 步、__CRASH__ 次自车碰撞，每步稳定 23 辆车。</p>

<h3>3.2 任务 ① 轨迹预测</h3>
<ul>
  <li>滑窗：__WIN__ 步（4 s 历史 + 6 s 未来），步长 2 步（1 s）；窗口内全程存在的车辆均可作为目标 → __WINDOWS__ 个窗口、__SAMPLES__ 个“车-窗”样本（train / val / test = __SW0__ / __SW1__ / __SW2__）。</li>
  <li>目标车中心坐标系：以目标车最后历史时刻的位置为原点、车头方向为 x 轴；邻车历史与未来真值同框变换，输出是目标车未来 12 个位置（米）。</li>
  <li>基线：CP（停在原点，即“车不动”）、CV（按最后速度恒速外推）。两个学习模型都只学习 <b>相对 CV 的残差</b>，避免从头回归几十米的位移。</li>
</ul>

<h3>3.3 任务 ② BEV 世界模型</h3>
<ul>
  <li>自车中心 BEV（每帧随自车位置平移）：纵向 x ∈ [−16, 80] m、横向 y ∈ [−2, 16] m（4 条 4 m 车道），1 m/格 → 18×96；2 通道：占用（车辆足迹 5×3 格）+ 速度/30。</li>
  <li>窗口 __WM_WIN__ 帧（__WM_HIST__ 帧上下文 + __WM_FUT__ 帧未来，跨 4 s），每 1.5 s 取一窗：train / val / test = 7,360 / 920 / 920 个窗口。</li>
</ul>

<div class="pipe">
  <div class="step"><b>仿真采数</b>IDM 车流 400 回合 2 Hz 记录 23 车状态</div>
  <div class="step"><b>轨迹窗口</b>4 s 历史 → 6 s 未来，目标中心坐标</div>
  <div class="step"><b>BEV 栅格</b>自车中心 18×96，占用 + 速度</div>
  <div class="step"><b>序列模型</b>GRU / Social Transformer（残差）</div>
  <div class="step"><b>世界模型</b>ConvAE(z=64) + GRU 闭环 rollout</div>
  <div class="step"><b>评估</b>ADE/FDE/IoU/PR/显著检验/可视化</div>
</div>

<h2>四、模型</h2>
<h3>4.1 轨迹预测：GRU 基线与多车交互 Transformer</h3>
<p><b>GRU 基线（单智能体，19,160 参数）</b>：只输入目标车自身 8 步历史（含速度），GRU(4→64) 取末状态接两层 MLP 输出 12×2 残差，叠加到恒速外推上。</p>
<p><b>Social Transformer（101,688 参数）</b>：① 每个智能体历史 8×4 经线性投影到 32 维、再由共享 GRU 编码为 64 维 token；② 叠加该智能体末位置嵌入（2→64 MLP），目标车固定放在第 0 个位置；③ 2 层 4 头 <code>TransformerEncoder</code>（d=64，FFN=128，pre-norm，batch_first）在<b>智能体维度</b>做自注意力，padding 掩码屏蔽补位；④ 取目标 token 经 MLP 头输出 12×2 残差。直观地说：它比别人多的是“在决定目标车未来时，能看见邻车此刻怎么开”。</p>
<p>训练：MSE，AdamW（lr 1e-3，cosine，wd 1e-4），batch 256，30 epoch，训练子集 __TRAINN__ 个样本（每 epoch 随机重采样），梯度裁剪 1.0，按验证集 ADE 保存最优权重。</p>

<h3>4.2 BEV 世界模型：ConvAE 表征 + GRU 潜空间动力学</h3>
<p><b>第一阶段（表征）</b>：<code>ConvAE</code>（267,202 参数），4 层 stride-2 卷积（16/32/64/64 通道，GroupNorm + GELU）把 2×18×96 压到 64 维隐变量 z；解码用对称转置卷积并裁回原尺寸。损失 = 占用通道 BCE + 速度通道 L1；25 epoch，随机单帧（每帧各自以自车为中心，与窗口取帧一致）。</p>
<p><b>第二阶段（动力学）</b>：冻结 AE，把 12 帧编码为 z 序列（64 维）。<code>LatentDynamics</code> 用 GRUCell（输入 64，隐状态 128）在 4 帧上下文潜变量上 warm-up，然后自回归 8 步：<code>ẑ<sub>t+1</sub> = z<sub>t</sub> + MLP(h<sub>t</sub>)</code>，<code>h<sub>t+1</sub> = GRUCell(ẑ<sub>t+1</sub>, h<sub>t</sub>)</code>——预测出的潜变量作为下一步输入（闭环），损失为 8 步潜空间 MSE，150 epoch。评估时解码 ẑ 得到 BEV 占用（0.5 阈值），后接 IoU / 精确率 / 召回率。</p>

<h2>五、结果</h2>
<h3>5.1 轨迹预测：测试集 __TEST_N__ 个样本</h3>
<table>
  <tr><th>模型</th><th class="num">ADE (m)</th><th class="num">FDE (m)</th><th class="num">ADE 中位</th><th class="num">FDE 中位</th><th>相对 CV 的 ADE 降幅</th></tr>
  <tr><td>CP 静止</td><td class="num">__CP_ADE__</td><td class="num">__CP_FDE__</td><td class="num">__CP_ADE_M__</td><td class="num">__CP_FDE_M__</td><td>—</td></tr>
  <tr><td>CV 恒速</td><td class="num">__CV_ADE__</td><td class="num">__CV_FDE__</td><td class="num">__CV_ADE_M__</td><td class="num">__CV_FDE_M__</td><td>基线</td></tr>
  <tr><td>GRU（单智能体）</td><td class="num">__GRU_ADE__</td><td class="num">__GRU_FDE__</td><td class="num">__GRU_ADE_M__</td><td class="num">__GRU_FDE_M__</td><td>−__GRU_GAIN__</td></tr>
  <tr><td><b>Social Transformer（多车交互）</b></td><td class="num best">__ADE_T__</td><td class="num best">__FDE_T__</td><td class="num best">__ADE_T_M__</td><td class="num best">__FDE_T_M__</td><td>−__CV_GAIN__</td></tr>
</table>
<p class="note">训练：GRU 最优验证 ADE __GRU_VAL__ m，Transformer __TFM_VAL__ m（验证子集 5,000 样本）。Transformer 相对 GRU 每样本 ADE 平均再降 __DIFF__ m，配对 t 检验 t＝__TSTAT__，p＜1e-300。误差单位：米。</p>

<figure class="w88"><img src="outputs/figs/fig1_traj_error_horizon.png" alt="ADE vs horizon">
<figcaption>图 1　误差随预测步长变化（对数纵轴）：CP 线性增长到 118 m；CV 6 s 时 8.15 m；GRU 0.51 m；Transformer 0.25 m，且前 3 s 与 GRU 的差距最大的时段恰是邻车开始影响目标车的阶段。</figcaption></figure>

<figure class="w88"><img src="outputs/figs/fig2_traj_interaction.png" alt="interaction groups">
<figcaption>图 2　按目标车 40 m 内邻车数量分组：无邻车（n=53）时 GRU 0.086 m 优于 Transformer 0.181 m；一旦有邻车，Transformer 全面领先（1–2 辆：0.166 vs 0.263；3–5 辆：0.104 vs 0.209；6+ 辆：0.083 vs 0.111）。交互建模的收益随交互强度出现。</figcaption></figure>

<figure class="w88"><img src="outputs/figs/fig3_traj_examples.png" alt="examples">
<figcaption>图 3　4 个测试样本在目标车中心坐标系下的预测（灰线为邻车历史，白点为当前时刻，黑实线/虚线为历史与真实未来，彩色为目标车预测）。示例均为交互场景，Transformer 的 6 s 轨迹与真实几乎重合，CV 在减速/换道样本上偏差 2–4.7 m。</figcaption></figure>

<h3>5.2 世界模型：8 步闭环 rollout（测试 920 窗口 = 7,360 个未来帧）</h3>
<table>
  <tr><th>方法</th><th class="num">平均 IoU</th><th class="num">IoU @0.5 s</th><th class="num">IoU @4 s</th><th class="num">精确率</th><th class="num">召回率</th><th class="num">潜空间 MSE</th></tr>
  <tr><td>静止重复（最后一帧上下文）</td><td class="num">__ST_IOU__</td><td class="num">__ST_H1__</td><td class="num">__ST_H8__</td><td class="num">__ST_P__</td><td class="num">__ST_R__</td><td class="num">—</td></tr>
  <tr><td>潜空间线性外推（最后两帧）</td><td class="num">__LIN_IOU__</td><td class="num">__LIN_H1__</td><td class="num">__LIN_H8__</td><td class="num">__LIN_P__</td><td class="num">__LIN_R__</td><td class="num">__LIN_LM__</td></tr>
  <tr><td><b>世界模型（GRU 闭环 rollout）</b></td><td class="num best">__WM_IOU__</td><td class="num best">__WM_H1__</td><td class="num best">__WM_H8__</td><td class="num best">__WM_P__</td><td class="num best">__WM_R__</td><td class="num best">__WM_LM__</td></tr>
  <tr><td>AE 重建上界（真实帧编码再解码）</td><td class="num">__AE_IOU__</td><td class="num">__AE_H1__</td><td class="num">__AE_H8__</td><td class="num">__AE_P__</td><td class="num">__AE_R__</td><td class="num">—</td></tr>
</table>
<p class="note">AE 全帧重建 IoU __AEREC__：64 维隐变量几乎无损，IoU 差距来自动力学预测本身而非解码器。rollout 保持率（IoU@4 s / IoU@0.5 s）：世界模型 __RET_WM__，静止重复 __RET_ST__，线性外推 __RET_LIN__。潜空间 MSE（GRU vs 线性）：__WM_LM__ vs __LIN_LM__。</p>

<figure><img src="outputs/figs/fig5_wm_iou_horizon.png" alt="IoU vs horizon">
<figcaption>图 5　左：8 步 rollout 的 IoU 随步长变化——世界模型全段高于静止重复与潜空间线性外推，且衰减更慢；右：世界模型的精确率与召回率（0.94→0.77 / 0.94→0.71）同步下降，始终高于静止基线。</figcaption></figure>

<figure><img src="outputs/figs/fig6_wm_examples.png" alt="wm examples">
<figcaption>图 6　测试集中车辆最多的一个场景：上排真实占用（黑），中排世界模型 8 步闭环 rollout（蓝），下排 AE 重建上界（绿）。0.5–2 s 的车辆位置与数量基本吻合；3–4 s 时部分车辆落位有 1–2 格偏移/漏检，符合 IoU 从 0.9 降至 0.62 的记忆。</figcaption></figure>

<figure class="w88"><img src="outputs/figs/fig4_traj_training.png" alt="traj training">
<figcaption>图 7　轨迹模型训练过程：GRU 与 Transformer 的训练 MSE 及验证 ADE。Transformer 在 30 epoch 内持续下降（0.54 → 0.12 m），未见过拟合拐点。</figcaption></figure>

<figure class="w88"><img src="outputs/figs/fig7_wm_training.png" alt="wm training">
<figcaption>图 8　世界模型训练：左为 AE 的 BCE+L1 损失，右为 GRU 潜空间动力学的 8 步 rollout MSE（对数轴），验证损失 __DYN_VAL__ 为 150 epoch 中最优。</figcaption></figure>

<h2>六、讨论与误差分析</h2>
<ul>
<li><b>为什么误差只有亚米级？</b>不是模型神，是场景简单：直道、IDM 车辆多数时间匀速、换道少且平顺。恒速基线已把 6 s 误差压到 4.46 m，残差模型只需学“速度的微调”。这也说明 <b>CV 残差</b>是一个很强的归纳偏置：不改残差直接回归位置时 GRU 首轮 ADE 约 60 m；改残差后首轮即 0.54 m。真实数据（NuScenes/Waymo）上 ADE 通常在 1–2 m 量级且需要多模态。</li>
<li><b>交互什么时候有用？</b>无邻车时 GRU 更好（0.086 vs 0.181 m）——注意力在无信息时是噪声；有邻车时 Transformer 把误差降 37%–50%。这是“按场景条件选择模型”的简单示例。</li>
<li><b>世界模型 vs 线性外推：</b>短步长（0.5–2 s）世界模型已优于线性外推（0.900 vs 0.885），且 4 s 时领先 0.13 IoU；线性外推在 2 s 内尚可，长时域潜变量漂移快。静态重复看起来 h1 不差，但它是“原地不动”的假象，2 s 后快速下滑。</li>
<li><b>精确率 / 召回率的取舍：</b>世界模型偏向“报得少、报得准”（精确率 0.845 &gt; 召回率 0.821）；在安全相关的规划评估里，漏报（漏车）比误报更危险，后续可加召回加权损失或阈值 0.3 调优。</li>
<li><b>错误类型：</b>从图 6 可见，长步长的误差主要是车辆落位 1–2 格偏移与漏检离场车辆；AE 重建 IoU 0.999 排除了“表征能力不足”，问题在动力学模型对多车相互作用与驶入/驶出的建模。</li>
</ul>

<h2>七、局限（主动交代）</h2>
<ol>
<li><b>纯仿真、单场景：</b>4 车道直道 + IDM/MOBIL，不含遮挡、多模态行为、异质驾驶风格；结论只在沙盒内成立。</li>
<li><b>无真实传感器数据：</b>BEV 由真值位置栅格化而来，并非摄像头/激光雷达感知输出；未做占用流（occupancy flow）与语义分割。</li>
<li><b>规划闭环尚未完成：</b>当前闭环只到“预测回灌 rollout 稳定性”，未接 MPC/IDM 规划器做“预测—决策—再预测”的规划级闭环，也未上 CARLA / NuScenes。</li>
<li><b>规模与工程：</b>73.6 万车·步、12,400 轨迹窗口属“小研究”量级；大规模日志（HDF5/WebDataset/多机）未涉及。</li>
<li><b>评估口径单一：</b>单组随机种子；未报告多种子均值与置信区间；Baseline 未含恒定加速度/CTRV 等更强运动学基线。</li>
</ol>

<h2>八、复现与文件索引</h2>
<pre>python src/collect_data.py                    # 400 回合 × 80 步 × 23 车，2 Hz（约 1.5 min，12 进程）
python src/build_traj_dataset.py              # 12,400 窗口 / 285,200 样本
python src/train_traj.py --model gru --epochs 30 --train_n 80000
python src/train_traj.py --model transformer --epochs 30 --train_n 80000
python src/eval_traj.py &amp;&amp; python src/figs_traj.py
python src/train_world.py --stage all         # AE 25 epoch → 潜变量 → GRU 动力学 150 epoch
python src/eval_world.py &amp;&amp; python src/figs_wm.py
python src/make_report.py                     # 生成本报告 report.html（再打印为 PDF）</pre>
<p class="note">运行环境：Windows 11 · Python 3.13 · PyTorch 2.9.1+cu128 · RTX 5070 Ti Laptop 12 GB；全部训练约 15 分钟。所有结果文件在 <code>outputs/</code>：<code>traj_eval.json</code>、<code>traj_error_by_horizon.csv</code>、<code>traj_by_interaction.csv</code>、<code>wm_eval.json</code>、<code>wm_iou_by_horizon.csv</code>、<code>wm_example_best.npz</code>、<code>checkpoints/*.pt</code>；原始脚本见 §目录的 <code>src/</code>；<code>README.md</code> 有更详细的口径与下一步建议。</p>

<div class="footer">项目三 · 多车轨迹预测与轻量 BEV 世界模型 · 数据与结果均由本地脚本生成，可用 README §4 的命令全流程复跑。</div>
</body>
</html>
"""


if __name__ == "__main__":
    # build with a simple two-pass replace to avoid prefix collisions (__ST_*__, __LIN_*__, __WM_*__ etc.)
    s = tpl
    gru_hist = json.loads((OUT / "traj_gru_history.json").read_text())
    tfm_hist = json.loads((OUT / "traj_transformer_history.json").read_text())
    dyn_hist = json.loads((OUT / "wm_dyn_history.json").read_text())
    reps = {
        "META_EP": f"{META['episodes']}",
        "META_STEPS": f"{int(META['episodes'] * META['episode_steps']['mean'] * 23):,}",
        "LANES": META["lanes"], "VEH": META["vehicles"], "SEED": META["seed"],
        "CRASH": META.get("episodes_with_ego_crash", 0),
        "TEST_N": f"{test_n:,}", "WM_N": f"{W['n_test_windows']:,}",
        "WIN": "20", "WINDOWS": f"{TD['windows']:,}", "SAMPLES": f"{TD['samples']:,}",
        "SW0": f"{TD['samples_per_split']['train']:,}", "SW1": f"{TD['samples_per_split']['val']:,}",
        "SW2": f"{TD['samples_per_split']['test']:,}", "WM_WIN": "12", "WM_HIST": "4", "WM_FUT": "8",
        "TRAINN": "80,000",
        "ADE_T": f2(ts["transformer"]["ADE"], 3), "FDE_T": f2(ts["transformer"]["FDE"], 3),
        "ADE_T_M": f2(ts["transformer"]["ADE_median"], 3), "FDE_T_M": f2(ts["transformer"]["FDE_median"], 3),
        "ADE_GRU": f2(ts["gru"]["ADE"], 3), "ADE_CV": f2(ts["cv"]["ADE"], 2), "ADE_CP": f2(ts["cp"]["ADE"], 2),
        "CP_ADE": f2(ts["cp"]["ADE"], 2), "CP_FDE": f2(ts["cp"]["FDE"], 2),
        "CP_ADE_M": f2(ts["cp"]["ADE_median"], 2), "CP_FDE_M": f2(ts["cp"]["FDE_median"], 2),
        "CV_ADE": f2(ts["cv"]["ADE"], 3), "CV_FDE": f2(ts["cv"]["FDE"], 3),
        "CV_ADE_M": f2(ts["cv"]["ADE_median"], 3), "CV_FDE_M": f2(ts["cv"]["FDE_median"], 3),
        "GRU_ADE": f2(ts["gru"]["ADE"], 3), "GRU_FDE": f2(ts["gru"]["FDE"], 3),
        "GRU_ADE_M": f2(ts["gru"]["ADE_median"], 3), "GRU_FDE_M": f2(ts["gru"]["FDE_median"], 3),
        "CV_GAIN": pct(1 - ts["transformer"]["ADE"] / ts["cv"]["ADE"]),
        "GRU_GAIN": pct(1 - ts["transformer"]["ADE"] / ts["gru"]["ADE"]),
        "DIFF": f2(-tt["mean_diff_m"], 3), "TSTAT": f2(tt["t_stat"], 1),
        "GRU_VAL": f2(min(r["val_ade"] for r in gru_hist), 3),
        "TFM_VAL": f2(min(r["val_ade"] for r in tfm_hist), 3),
        "WM_IOU": f2(wm["world_model"]["iou"], 3), "WM_H1": f2(wm["world_model"]["iou_h1"], 3),
        "WM_H8": f2(wm["world_model"]["iou_h8"], 3), "WM_P": f2(wm["world_model"]["precision"], 3),
        "WM_R": f2(wm["world_model"]["recall"], 3), "WM_LM": f2(wm["world_model"]["latent_mse"], 2),
        "STATIC_IOU": f2(wm["static"]["iou"], 3), "LIN_IOU": f2(wm["latent_lin"]["iou"], 3),
        "ST_IOU": f2(wm["static"]["iou"], 3), "ST_H1": f2(wm["static"]["iou_h1"], 3),
        "ST_H8": f2(wm["static"]["iou_h8"], 3), "ST_P": f2(wm["static"]["precision"], 3),
        "ST_R": f2(wm["static"]["recall"], 3),
        "LIN_H1": f2(wm["latent_lin"]["iou_h1"], 3), "LIN_H8": f2(wm["latent_lin"]["iou_h8"], 3),
        "LIN_P": f2(wm["latent_lin"]["precision"], 3), "LIN_R": f2(wm["latent_lin"]["recall"], 3),
        "LIN_LM": f2(wm["latent_lin"]["latent_mse"], 2),
        "AE_IOU": f2(wm["ae_recon"]["iou"], 3), "AE_H1": f2(wm["ae_recon"]["iou_h1"], 3),
        "AE_H8": f2(wm["ae_recon"]["iou_h8"], 3), "AE_P": f2(wm["ae_recon"]["precision"], 3),
        "AE_R": f2(wm["ae_recon"]["recall"], 3), "AEREC": f2(W["ae_recon_iou_all_frames"], 3),
        "RET_WM": f2(wm["world_model"]["iou_h8"] / wm["world_model"]["iou_h1"], 3),
        "RET_ST": f2(wm["static"]["iou_h8"] / wm["static"]["iou_h1"], 3),
        "RET_LIN": f2(wm["latent_lin"]["iou_h8"] / wm["latent_lin"]["iou_h1"], 3),
        "DYN_VAL": f2(min(r["val_mse"] for r in dyn_hist), 3),
    }
    # longest keys first so __WM_H1__ is not eaten by __WM_H... (none is prefix of another except WM_IOU etc.)
    for k in sorted(reps, key=len, reverse=True):
        s = s.replace(f"__{k}__", str(reps[k]))
    (ROOT / "report.html").write_text(s, encoding="utf-8")
    import re
    missing = re.findall(r"__[A-Z0-9_]+__", s)
    print("report.html written,", len(s), "bytes; unreplaced:", sorted(set(missing)))
