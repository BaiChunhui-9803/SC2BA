# DyIM-CHRL 后续机理实验与跨平台推进 — Agent 任务交接提示词

> 可直接将以下整段内容（或根据需要勾选其中某几个 Task）发给新的 Coding Agent 作为开场指令。所有依赖脚本均已整理在 `D:\Binich\project\SC2BA-Lab\hrl_v2\mechanistic_kit\` 中，开箱即用。

---

## 复制给下一位 Agent 的完整提示词

```markdown
你正在接手 **SC2BA-Lab / DyIM-CHRL (`hrl_v2`)** 项目的后续机理补充实验、跨平台实机验证与可视化更新任务。请全程使用中文回复，并严格遵守仓库约定与安全红线。

### 一、仓库与已有成果基线（请勿重复跑已完成项）

1. **核心代码仓库**：`D:\Binich\project\SC2BA-Lab`（`hrl_v2/` 为 DyIM-CHRL 主代码；`bch/` 为旧版协议请勿改动）。
2. **已完成并 100% 本地备份的主实验批次**（严禁覆盖或删除）：
   - `D:\Binich\project\SC2BA-Lab\hrl_v2\runs\v14_dyim_v3`：618/618（597 训练臂 + 21 PK；含 597 份 `checkpoint_final.pt`、405 份 `codebook_evolution.jsonl`、198 组结构消融、72 组 IM 核函数敏感性）。
   - `D:\Binich\project\SC2BA-Lab\hrl_v2\runs\v15_anneal_eval`：597/597（尾部激进退火续训 `T: 1.0 -> 0.08, ent -> 5%`；100% 备份齐全）。
   - 正在/近期运行中的批次：`v16_pymarl_baselines`（CPU 服务器上的 VDN/IQL/QTRAN/COMA 对比基线）；本地仓库还包含 `v17_distributed.py` 与 `anneal.py`（`AdaptiveAnnealController` 闭环自适应退火）。
3. **已完成的前三项零重训机理深度分析与出版级图表**（输出目录：`D:\Binich\project\SC2BA-Lab\hrl_v2\figures\mechanistic_v14_v15\`）：
   - **实验 1（原型战术语义与回报一致性）**：9 组代表模型 × 54 局 = 486 局真实 SC2 离线探针（9,134 宏步），已出图 `fig_mech1_prototype_semantics.{pdf,png}`。
     - 结论：`DyIM-v3` 高频原型跨 7.1–7.8/9 对手复用（归一化熵 0.80–0.85）；原型内剩余回报 $R_{\mathrm{rem}}$ 方差解释率 $\eta^2=0.835$（优于 `ab-no-im` 0.769），`1c3s5z` 接触距 $d_{\min}$ 解释率达 93.6%。
   - **实验 2（动态码本 Split/Merge/Prune 机制与 19 场景周转）**：解析全部 405+405 份 `codebook_evolution.jsonl`，已出图 `fig_mech2_codebook_dynamics.{pdf,png}`。
     - 结论：30% 预热门控 0/8,192 违规触发；事件窗口（$W=\pm 5$）证 Split 显著降 TD-std（$p=1.5\times 10^{-26}$）与 Spread（$p=1.8\times 10^{-303}$），Prune 清死槽并提熵，Merge 无损压缩冗余且 50.4% 发生在 $K\ge 46$ 触顶期以腾挪槽位；`dyim-v3` 相比固定 `ab-fixed-k (K=8)` 在 SC2BA 核心五图提升 **+12.65 pp**（$p=0.0479$）。
   - **实验 3（交战区交叉注意力、异构聚类、技能分化与跨平台验证）**：已出图 `fig_mech3_attention_and_clustering.{pdf,png}` 与 `fig_mech4_ablation_and_kernel_sens.{pdf,png}`。
     - 结论：交战区对数偏置提升 Top-25% 交战区注意力质量 **+10.2 至 +20.4 pp**（$p<10^{-140}$）；角色-空间聚类提升兵种纯度最高 **+18.0 pp**（`1c3s5z`）与槽位连续性 **+14.3 至 +24.0 pp**；`MMM` 零监督涌现出冲锋 `s2`、集火推进 `s0`（最低血量集火 71.4%）、风筝 `s5`、沿 $+\nabla B$ 安全撤退治疗 `s4`（医疗占比 94.1%）。
     - **跨平台数值验证已完成**：5 组 Linux 训练 `.pt` 在本机 Windows 11（Ryzen 9 7900X + RTX 4070 CUDA）上回放 320 帧真实战斗全张量，SHA-256 指纹 5/5 一致，原型/粒度/技能/动作 **100.0%** 匹配，`max|ΔATIF| ≤ 2.38e-7`，Windows CPU 宏步延迟仅 **3.93–4.73 ms**。
     - **重要诊断发现（用于指导后续退火实验）**：`v15` 尾部激进退火（$T\to 0.08$）虽推高所有同策略训练期 Rolling-100（`+6 至 +20 pp`），但诱发多对手未见布局过拟合（`DyIM-v3` `-7.8 pp`, `MAPPO` `-10.5 pp`），仅课程版 `dyim-v3-curr` 稳住未见布局泛化（`-0.2 pp`, `68.2%` 居 `v15` 第一）。

---

### 二、已整理好的可直接复用脚本工具包

全部位于 `D:\Binich\project\SC2BA-Lab\hrl_v2\mechanistic_kit\`（零临时目录依赖）：

| 文件路径 | 功能说明 | 典型调用方式 |
| :--- | :--- | :--- |
| `hrl_v2/mechanistic_kit/mechanistic_probe.py` | 零重训冻结机理探针（自动重映射 Linux/Win `plan_path` 与 `legacy_map_root`，兼容 `v14`/`v17` 签名；采集原型、ATIF 4通道、反事实注意力、角色vs纯XY聚类、技能位移行为及跨平台回放帧） | `python hrl_v2/mechanistic_kit/mechanistic_probe.py --arm-id <id> --ckpt <checkpoint_final.pt> --out-dir <out> --repeats 3 --save-replay` |
| `hrl_v2/mechanistic_kit/analyze_mechanistic_corpus.py` | 全量 `v14`/`v15` 码本日志去重统计 + 396 消融 + 144 核敏感性 + 退火诊断，输出 `mechanistic_stats_summary.json` | `python hrl_v2/mechanistic_kit/analyze_mechanistic_corpus.py` |
| `hrl_v2/mechanistic_kit/analyze_probe_telemetry.py` | 离线探针全量统计（ANOVA $\eta^2$、100次置换零假设、Kruskal-Wallis、跨对手复用熵、层级 NMI、反事实注意力与聚类 Wilcoxon 检验），输出 `mechanistic_probe_summary.json` | `python hrl_v2/mechanistic_kit/analyze_probe_telemetry.py` |
| `hrl_v2/mechanistic_kit/verify_win_crossplatform.py` | Linux 训练 `.pt` $\to$ Windows CPU & RTX 4070 CUDA 320 帧数值/决策一致性与延迟基准，输出 `crossplatform_parity_win.json` | `python hrl_v2/mechanistic_kit/verify_win_crossplatform.py` |
| `hrl_v2/mechanistic_kit/run_qa_all.py` | 调用 `academic-figure-skill/scripts/qa_validator.py` 批量校验全部绘图脚本 | `python hrl_v2/mechanistic_kit/run_qa_all.py` |
| `hrl_v2/run_win_sc2_parity_check.ps1` | 本机 Windows 交互桌面 (`WinSta0\Default`) 一键实机 `SC2 5.0.16` 跨平台冻结评估对拍脚本 | 见下方 Task 2 |
| `hrl_v2/figures/mechanistic_v14_v15/plot_fig_m{1..4}_*.py` | 4 张 183mm 双栏出版级图表生成脚本（含资产确认表、色盲友好 CNS 配色、`pdf.fonttype=42`） | `python plot_fig_m*.py` |

---

### 三、接下来需要推进的实验任务（按优先级执行）

#### Task 1（P0，高学术价值，直接补齐《20261130 两周小结》方案 4a 因果证据）：分裂 / 合并 / 剪枝单操作独立开关消融
- **目标**：现有实验只有「动态 $K_t$ vs 固定 $K=8$」的整体对比和事件窗口统计，尚未做**三操作的独立因果拆解**。需新增 3 个向后兼容消融组：`ab-no-split`（禁分裂，保留初始/合并剪枝对照）、`ab-no-merge`（只分裂+剪枝，禁双模拟合并）、`ab-no-prune`（只分裂+合并，禁死槽剪枝），直接量化 Split、Merge、Prune 各自对胜率、最终有效容量 $K_t$、使用熵 $H_t/\ln K_t$ 及触顶后槽位周转率的独立净贡献。
- **精确代码改动点（仅 ~25 行，保持旧 checkpoint 100% 兼容）**：
  1. `hrl_v2/config.py`：`HRLv2Config` 新增 `enable_split: bool = True`, `enable_merge: bool = True`, `enable_prune: bool = True`（默认值全 `True`，不影响既有配置）。
  2. `hrl_v2/upper_abstraction.py`：`DynamicVQCodebook.maybe_split_and_merge()`（L402–541）分别用 `if self.cfg.enable_prune:` 守卫 `# 1. Prune`（L408–427）、`if self.cfg.enable_split and self.num_active < self.cfg.max_prototypes:` 守卫 `# 2. Split`（L430–489）、`if self.cfg.enable_merge and self.num_active > self.cfg.min_prototypes:` 守卫 `# 3. Merge`（L492–539）。
  3. `hrl_v2/run_experiment.py`：暴露 `--no-split`、`--no-merge`、`--no-prune` CLI 参数并写入 `HRLv2Config`，同时补充轻量单测验证三个开关独立生效且不破坏 `tests/test_hrl_v2_offline.py`。
- **推荐实验矩阵（轻量精准，避免盲目铺大）**：
  - 优先选高频周转的 **3 张高复杂度异构图**：`MMM`（15k eps）、`1c3s5z`（20k eps）、`3s5z_vs_3s6z`（20k eps，Merge 80 次/run 最适合暴露 `ab-no-merge` 退化！）× `pool-all9` × 3 消融（`ab-no-split`, `ab-no-merge`, `ab-no-prune`）× 3 seeds (`101, 202, 303`) = **27 组**（直接与 `v14_dyim_v3` 已有同图同种子 `dyim-v3` 和 `ab-fixed-k` 配对对比，零重复训练基线！）。
  - 存放目录隔离至新批次：`D:\Binich\project\SC2BA-Lab\hrl_v2\runs\v18_codebook_ops_ablation\`（勿混入 `v14_dyim_v3`）。
- **运行方式与算力选择**：
  - 优先先在**本机 Windows**（需在用户交互桌面 `WinSta0\Default` 运行，6 并发，或仅跑 `MMM` 9 组先行验证）或 **Linux CPU 服务器**（检查剩余空闲核与 `v16` 占用后用空闲 CPU 核跑，注意先同步新增的 3 个开关代码到远端个人目录）。
- **验收标准**：
  - 27/27 组产出 `done.json`、`report.json`、`codebook_evolution.jsonl`、`checkpoint_final.pt`；
  - 输出独立因果贡献表（`Full DyIM-v3` vs `no-merge` vs `no-prune` vs `no-split` vs `fixed-k=8` 的胜率、有效 $K_t$、$H_t/\ln K_t$、触顶后新 Split 次数与配对 Wilcoxon 检验），并基于 `academic-figure-skill` 新增 1 张出版级对比图（或增补为 Figure M5）。

#### Task 2（P0，约 20–30 分钟）：本机 Windows 实机 `SC2 5.0.16` 跨平台引擎胜率对拍
- **背景**：先前已完成 Linux `.pt` $\to$ Windows CPU / RTX 4070 CUDA 的 320 帧张量数值与决策 100% 一致性验证，但尚未在交互桌面 `WinSta0\Default` 实机跑 Windows `SC2_x64.exe (5.0.16)` 引擎以对比 Linux `SC2 4.10` 的实际对局胜率差异。
- **执行方式**：
  - 若当前会话拥有交互桌面 `WinSta0\Default` 权限（可先用 `bch/run_v11.ps1 -CheckOnly` 检测），直接执行：
    ```powershell
    powershell -NoProfile -ExecutionPolicy Bypass -File D:\Binich\project\SC2BA-Lab\hrl_v2\run_win_sc2_parity_check.ps1 -Repeats 2 -Device cuda
    ```
  - 若当前会话仍处于非交互隔离桌面（`WinSta0\exebox-...`），严禁尝试绕过桌面隔离，请直接提示用户在其本地 PowerShell 窗口执行上述命令，待结果生成至 `hrl_v2/figures/mechanistic_v14_v15/win_live_sc2_parity/` 后再接续汇总。
- **验收标准**：生成 Windows `SC2 5.0.16` vs Linux `SC2 4.10` 同权重冻结胜率、平均血量差与编码延迟对照表。

#### Task 3（P1，回应两周小结方案 2 + 退火过拟合诊断）：固定码本容量扫描 $K \in \{8, 16, 32, 48\}$ 与温和退火验证
- **子任务 3A（固定容量扫描，18 组）**：在 `MMM` 与 `1c3s5z`（`pool-all9`, 3 seeds）上补充静态固定码本 `K=16`、`K=32`、`K=48`（复用 `--no-dynamic-codebook --init-prototypes K`），与已有 `ab-fixed-k (K=8)` 和动态 `dyim-v3` 绘制「胜率 & 熵利用率 $H/\ln K$ 随容量 $K$ 变化曲线」，直接回答审稿人“如果直接把静态码本设大到 $K=48$ 能否替代动态分裂/合并？”的核心质疑。
- **子任务 3B（温和退火对比，15 组）**：针对图 M4-d 揭示的 `v15`（$T\to 0.08$）过度退火问题，从 `v14_dyim_v3` 的 SC2BA 核心五图 `pool-all9`（3 seeds）出发做轻量续训（+3k eps），对比温和退火终点 $T \to 0.40$（熵缩放 `0.30`）与 `v15`（$T\to 0.08$）以及 `anneal.py` 闭环 `AdaptiveAnnealController` 在训练 R100 与未见布局冻结胜率上的帕累托前沿。

#### Task 4（P2，运维收口）：`v16_pymarl_baselines` 进度核验与备份汇总
- 检查 `cpu` 服务器上 `v16_pymarl_baselines`（384 组 VDN/IQL/QTRAN/COMA）是否已全部跑完；若已完成，将其 `report.json`/`done.json`/`learning_curve.json` 同步备份至本地 `hrl_v2/runs/v16_pymarl_baselines/`，核验完整度并汇总与 `v14/v15` 的统一对比表。

---

### 四、硬性环境约束与安全红线（必须严格遵守）

1. **Python 与环境规范（Windows 本机）**：
   - 必须使用 `C:\Users\Binich\.conda\envs\smacv2\python.exe`（Python 3.10, PyTorch `2.5.1+cu121`, RTX 4070 CUDA），严禁使用系统默认 Python 或 `SC2BA\.venv`。
   - PowerShell 启动 SC2 须使用 `-NoProfile -ExecutionPolicy Bypass`，并设置 `PYTHONUTF8=1`、`PYTHONIOENCODING=utf-8`、`PYTHONPATH=D:\Binich\project\SC2BA-Lab`、`SC2PATH=C:\Program Files (x86)\StarCraft II`，且将 `smacv2` 路径前置到 `PATH`。
   - 在 PowerShell 中避免写带转义双引号的内联 `python -c`，复杂脚本请写 `.py` 文件执行。
2. **远程 Linux 服务器红线（`gpu` / `cpu`，SSH 配置见 `E:\Binich\White Night City\src\studio\experiment-console-config.ts`）**：
   - **禁止向系统盘写任何文件**：所有代码、缓存（`TMPDIR`/`TEMP`/`TMP`/`PIP_CACHE_DIR`/`TORCH_HOME`）、日志与实验输出必须放在 `/data/Share/Student/2020/BaiChunhui/SC2BA-Lab/` 下，绝不写入 `~`、`/home` 或 `/tmp`。
   - **禁止干扰他人进程与已运行的 `v16` 任务**：先查 CPU 负载 / `nvidia-smi` 空闲卡再派发；严禁打印任何 SSH 密钥或凭据内容。
3. **Git 与代码库红线**：
   - 工作分支使用无前缀功能名（例如 `codebook-ops-ablation`）；**严禁 `git push` 到 `upstream`**，除非用户明确要求否则不要 commit/push 实验产物目录。
   - 不修改 White Night City 前端代码（`E:\Binich\White Night City`）与旧版 `bch/` 目录。
4. **可视化与统计规范（`academic-figure-skill`）**：
   - 所有新增图表须读取并严格遵循 `C:\Users\Binich\.gemini\config\skills\academic-figure-skill\SKILL.md`：脚本顶部带资产确认表、使用 CNS 色盲友好色板（禁 `tab10`/`jet`）、去上右边框、单栏 89mm / 双栏 183mm、`pdf.fonttype=42` 同出矢量 PDF + 300 DPI PNG、小样本叠加全部个体散点、跑 `run_qa_all.py` 校验，并用 `read_file` 逐张视觉检查渲染图确保零遮挡与零截断。
   - 严禁编造或静默降采样数据；所有统计结果须给出准确 $n$、中心趋势/离散度、检验方法与精确 $p$ 值。
```
