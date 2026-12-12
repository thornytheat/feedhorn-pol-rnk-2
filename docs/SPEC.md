# 数据契约、接口规范与运行指标 (`SPEC.md`)

## 1. 核心数据契约

### 1.1 观测任务 (`ObservationTask`)

| 字段 | 类型 | 约束与说明 |
| --- | --- | --- |
| `task_id` | `str` | 非空唯一观测任务标识 |
| `band_code` | `str` | 频段代号（`L`/`S`/`C`/`X`/`Ku`/`Ka`/`Q`/`W`） |
| `target_freq_ghz` | `float` | 目标中心频率（GHz），必须 `> 0` |
| `pol_mode` | `str` | 允许值：`LP_HV`、`CP_LR`、`DUAL_STOKES` |
| `window_start_mjd` | `float` | 观测窗口起始修正儒略日 |
| `window_end_mjd` | `float` | 观测窗口结束修正儒略日，须 `>= window_start_mjd` |
| `is_mmwave_rare` | `bool` | 是否标记为超宽带毫米波稀缺长尾观测任务 |
| `epoch_gen` | `str` | 任务所属规则代次标签，默认 `RG-2026-v1` |

### 1.2 馈源候选 (`FeedCandidate`)

| 字段 | 类型 | 约束与说明 |
| --- | --- | --- |
| `candidate_id` | `str` | 候选记录唯一标识，为空时视为无效槽位 |
| `task_id` | `str` | 关联的观测任务标识，无对应任务时记入孤儿丢弃 |
| `station_code` | `str` | 天线站编码（如 `ANT-01`） |
| `horn_id` | `str` | 馈源喇叭编码（如 `FH-C-01`），为空时按填充槽掩码过滤 |
| `center_freq_ghz` | `float \| None` | 实测中心频率（GHz）；缺失或哨兵值进入掩码隔离 |
| `bandwidth_ghz` | `float \| None` | 有效带宽（GHz） |
| `xpol_db` | `float \| None` | 交叉偏振隔离度（dB） |
| `sys_temp_k` | `float \| None` | 系统噪声温度（K） |
| `vswr` | `float \| None` | 电压驻波比 |
| `aperture_eff` | `float \| None` | 馈源照明效率 |
| `gain_dbi` | `float \| None` | 馈源增益（dBi） |
| `pol_mode` | `str` | 馈源实测偏振模式 |
| `obs_mjd` | `float` | 采样时刻，必须落在 `[window_start_mjd, window_end_mjd]` |
| `weight` | `float` | 初始候选权重，非有限值或 `<= 0` 时被掩码屏蔽 |
| `is_padding` | `bool` | 显式填充位标记，为 `True` 时不参与统计归约与梯度更新 |
| `relevance_grade` | `float` | 人工标定或实测适配相关性等级（`[0.0, 1.0]`） |
| `shard_id` | `str` | 所属子阵分片标识 |

### 1.3 六维编码特征 (`FEATURE_NAMES`)

1. `freq_mismatch_rel`：相对中心频段失配负惩罚 `-abs(center_freq - target_freq) / max(bandwidth, 1e-12)`
2. `xpol_margin_db`：交叉偏振隔离度相对频段底线余量 `xpol_db - xpol_floor_db`
3. `tsys_inv_eff`：频段标称噪温折算效率 `(aperture_eff * nominal_tsys_k) / max(sys_temp_k, 1e-12)`
4. `vswr_penalty`：超出目标驻波比的负惩罚 `-max(0, vswr - vswr_target)`
5. `gain_dbi_scaled`：极端值稳健压缩后的馈源增益
6. `pol_alignment_score`：偏振对齐分（完全一致 `1.0`、双斯托克斯兼容 `0.5`、失配 `0.0`）

## 2. 配置文件规范

- `config/band_profiles.json`：定义 `encoder_version`、缺失哨兵列表 `missing_sentinels`、极端量级压缩阈值 `extreme_abs_threshold` 及各频段参考电性能参数。
- `config/rfi_bounds.json`：定义标准波段与毫米波段噪温/隔离度/驻波比软硬界限、稳健偏差 Z 阈值 `max_rfi_mad_z`、降权系数 `downweight_factor`、稀缺毫米波保底权重 `rare_mmwave_min_weight` 及整片子阵损坏隔离比例 `corrupt_shard_ratio_threshold`。

## 3. SQLite WAL 账本表结构

- `rule_generations`：`rule_gen (PK)`、`encoder_version`、`weights_json`、`bias_str`、`version_num`、`active`、`created_at`
- `batch_commits`：`commit_key (PK)`、`batch_id`、`rule_gen`、`version_num`、`checkpoint_id`、`shard_ids_json`、`candidate_count`、`checksum`、`status`、`created_at`
- `weight_checkpoints`：`checkpoint_id (PK)`、`rule_gen`、`version_num`、`weights_json`、`bias_str`、`commit_key`、`created_at`
- `shard_receipts`：`(shard_id, commit_key) (PK)`、`rule_gen`、`status`、`retracted_reason`、`retracted_at`
- `batch_payloads`：`commit_key (PK)`、`payload_json`、`created_at`（撤回后重放下游干净批所用批负载）
- `batch_commits` 追加 `delta_weights_json`、`delta_bias_str`：该批相对上一版本的精确权重增量，供撤回时无损重放。

### 并发与幂等约定

- 重复提交相同 `commit_key` 且 `checksum` 相同：返回 HTTP `200` 与 `idempotent_replay: true`，不递增版本号，不重复步进权重。
- 重复提交相同 `commit_key` 但 `checksum` 不同：返回 HTTP `409`，抛出 `LedgerConflictError`。
- 重复提交已被撤回（`RETRACTED`）的 `commit_key`：返回 HTTP `409`，抛出 `LedgerConflictError`，绝不作为成功重放重复入账。
- 写入检查点时 `expected_version` 与当前账本版本不符：返回 HTTP `409`，抛出 `OptimisticLockError`。
- 撤回故障子阵 `/radio/shards/retract`：在单事务内把所有受损代次中该子阵对应活跃提交标记为 `RETRACTED`，并从各代次初始检查点重放其余 `COMMITTED` 提交的权重增量，从而剔除坏子阵贡献而保留下游干净批。撤回后发布的新版本号严格大于该代次历史版本，**版本号单调递增、不倒退、不撞车**；后续提交可从新版本继续推进。同一子阵重复撤回为幂等空操作。

## 4. HTTP 接口契约

- `GET /healthz` -> `200 {"status":"ok","service":"feedhorn_pol_rnk","active_rule_generation":...,"ledger_version":...}`
- `GET /routes` -> `200 {"routes":[...]}`
- `POST /radio/rank/align` -> 请求体包含 `batch_id`、`commit_key`、`batch_size`、`mode`、`tasks`、`candidates`；返回活跃候选数、屏蔽/裁剪计数、RFI 隔离计数、统计矩摘要、账本版本、NDCG@5 与按任务排序后的候选列表。
- `GET /radio/ledger` -> 返回当前激活规则、提交与撤回统计、检查点总数及最近提交记录。
- `POST /radio/shards/retract` -> 请求体 `{"shard_id":"...","reason":"..."}`；返回受影响提交列表、恢复后的检查点与版本号，以及 `restored_generations`（每个被重放代次的 `rule_gen`/`checkpoint_id`/`version_num`）。
- `POST /radio/rules` -> 请求体 `{"rule_generation":"...","reset_weights":[...],"reset_bias":"..."}`；返回新代次状态及已清空累积态计数 `purge_count`。

## 5. 演进兼容契约（Phase 2 预留）

- 候选特征字典反序列化 (`FeedCandidate.from_mapping`) 对未识别的扩展遥测字段保持向后容错，便于后续接入仰角、大气透射率与斯托克斯交叉项。
- `weight_checkpoints` 已保留递增主键 `checkpoint_id` 与来源 `commit_key`，后续可直接用于增量只读同步与跨站点审计回放。
