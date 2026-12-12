> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 射电阵列馈源喇叭波段偏振适配微批分片聚合与批不变排序 (`feedhorn_pol_rnk`)

面向多天线射电干涉阵列的馈源喇叭（Feedhorn）波段与偏振适配精排系统。系统基于 Python 3.11 纯标准库运行（零第三方依赖），围绕观测任务与馈源候选微批，提供观测窗裁剪、空槽掩码、版本化特征编码、射频干扰（RFI）分片隔离、高精度确定性子阵归约、代次锁定精排打分、SQLite WAL 账本持久化与五态批不变对拍验证。

## 本机快速验证与 CLI 探测

在项目根目录直接运行纯标准库单测与内置命令即可完成全链路自检，无需安装外部依赖包：

```bash
# 运行全部单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 兼容 pytest 收集执行
pytest -q

# 运行合成阵列微批演示与五态批不变对拍
PYTHONPATH=src python3 -m feedhorn_pol_rnk demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 内存基准
PYTHONPATH=src python3 -m feedhorn_pol_rnk bench --candidates 600 --batch-size 32

# 回放 RFI 突发、极端量级、观测窗越界与损坏分片回滚场景
PYTHONPATH=src python3 -m feedhorn_pol_rnk fault-replay

# 启动本机 HTTP 诊断与排序接口服务
PYTHONPATH=src python3 -m feedhorn_pol_rnk serve --host 127.0.0.1 --port 8080 --db /tmp/feedhorn_ledger.sqlite3
```

## 系统模块与数据流

核心代码位于 `src/feedhorn_pol_rnk/`，按单向无环依赖划分为七个独立领域子包：

1. `dish_catalog`：射电阵列观测任务与馈源候选批次接入、观测窗口 `[window_start_mjd, window_end_mjd]` 裁剪、空候选槽/填充位掩码过滤及规范键微批/子阵切分。
2. `band_encoder`：读取 `config/band_profiles.json`，按版本化频段参数执行中心频段失配、交叉偏振隔离度余量、系统噪温折算效率、驻波比惩罚与偏振对齐编码；隔离缺失哨兵并对极端量级做稳健压缩与零方差防护。
3. `rfi_quarantine`：读取 `config/rfi_bounds.json`，基于稳健中位数绝对偏差与物理安全界限识别 RFI 尖峰和损坏子阵分片，实施降权或隔离，同时保护 Q/W/D 超宽带毫米波稀缺长尾观测任务。
4. `beam_reduce`：采用规范排序与 `Decimal(prec=50)` 锚点平移代数完成一/二阶矩及加权梯度分片归约，抵御大偏移量级抵消并保障单条、微批、合批、乱序与多分片五态严格一致。
5. `pol_ranker`：代次锁定精排打分与正则化排序梯度累积器；规则换版时强制清空未提交累积态，支持 L2 梯度限幅步进及确定性同分决胜排序。
6. `array_ledger`：SQLite WAL 持久化账本，管理规则代次表、批次幂等提交回执、精排权重检查点快照、乐观锁版本校验及迟到异常子阵撤回回滚。
7. `gain_parity`：批前/批后候选排序一致性（NDCG@k、Kendall 一致度与分数残差）对账、五态等价对拍验证及吞吐/P95/内存基准测试。

详细架构设计与契约定义请参考 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## HTTP 接口清单

服务基于标准库 `http.server.ThreadingHTTPServer` 监听，所有请求与响应均为 JSON：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活检查、当前激活规则代次与账本版本号 |
| `GET` | `/routes` | 返回全部已注册路由说明 |
| `POST` | `/radio/rank/align` | 提交观测任务与馈源候选微批，执行编码、RFI 筛查、归约、精排更新与幂等落账 |
| `GET` | `/radio/ledger` | 查询当前激活规则、检查点数量与最近批次提交记录 |
| `POST` | `/radio/shards/retract` | 按 `shard_id` 撤回故障或迟到子阵提交，并回滚至最近干净权重检查点 |
| `POST` | `/radio/rules` | 切换激活规则代次，强制清空未落盘梯度累积态并登记新初始检查点 |

## 可选容器运行方式

如需在隔离容器中启动 HTTP 服务（宿主端口 `18556` 映射至容器 `8080`），可使用项目根目录的单服务 Compose 配置：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18556/healthz
docker compose down
```
