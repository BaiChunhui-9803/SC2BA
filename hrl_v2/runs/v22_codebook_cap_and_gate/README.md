# v22_codebook_cap_and_gate（已注册待跑 · Registered Pending）

- **注册时间**：2026-12-04T20:37:43+08:00
- **当前状态**：`registered_pending`（0 / 36 臂已跑；按用户要求先注册积累，暂不开跑）
- **配对基线**：`v14_dyim_v3`（同场景 × 同制度 × 同 3 种子 `101 / 202 / 303`）

## Track A：码本上限放宽实验（24 臂）
- **核心动机**：在图 6(a) 全 19 场景审计中，`3s5z_vs_3s6z`（220.6 次事件/run）、`1c3s5z`（118.0 次，$H/\ln K=0.910$，静态扫描 `K=16→32→48` 仍单调上升）、`MMM2`（102.0 次）与 `3s5z`（$H/\ln K=0.932$）均在训练中段触及 $K_{\max}=48$ 上限。其中 `1c3s5z` 与 `3s5z` 在 `algo_pool` 下落后于平铺基线，需要验证是否受限于 48 原型上限。
- **实验臂**：`1c3s5z`、`3s5z`、`3s5z_vs_3s6z`、`MMM2` × `pool-all9` × `{dyim-v3-kmax64, dyim-v3-kmax96}` × 3 seeds = **24 臂**。
- **关键观测指标**：终态冻结 `All` / `RL-8` 胜率、终态活跃原型数 $K_{\mathrm{fin}}$、归一化熵 $H/\ln K$、Split/Merge 震荡次数。

## Track B：0–30% 预热门控 Critic 稳定性消融（12 臂）
- **核心动机**：验证 0–30% 预热门控（`split_merge_warmup_frac=0.30`）在训练早期对 Critic 价值估计收敛与抑制震荡的直接因果效应，为图 6(b) 补齐 `with gate` vs `no gate` 的双线对比。
- **实验臂**：`MM8m (fixed-bot)`、`MMM (pool-all9)`、`1c3s5z (pool-all9)`、`3s5z_vs_3s6z (pool-all9)` × `ab-no-warmup-gate`（`split_merge_warmup_frac=0.0`）× 3 seeds = **12 臂**。
- **关键观测指标**：0–30% 阶段 `up_value_loss` / `low_value_loss` 均值与方差（波动度）、`mean_td_std`、过早分裂/剪枝次数、终态冻结胜率与 HP 净胜。
