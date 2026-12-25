# data/ 说明

本目录只保留小体积的元信息文件，原始数据与中间 `.npz` 不随仓库提交（体积大、可一键重生成）：

| 文件 | 生成方式 | 说明 |
|---|---|---|
| `raw/episodes/ep_XXXX.npz` | `python src/collect_data.py` | 400 回合车辆状态（T×N×6），约 8.7 MB |
| `traj_windows.npz` / `traj_samples.npz` | `python src/build_traj_dataset.py` | 12,400 轨迹窗口 / 285,200 样本 |
| `wm_latents_{train,val,test}.npz` | `python src/train_world.py --stage latents` | AE 编码的潜变量序列 |

`meta.json` 记录采集元信息（400/400 回合跑满 80 步、0 碰撞），`traj_dataset_info.json`、`wm_latents_info.json` 记录划分与窗口数量。
