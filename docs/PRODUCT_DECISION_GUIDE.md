# HeteroBench 推理选型指南

**单请求先验证 DCU。CPU 回退先测 16 线程。大批量逐组判断 FP16 收益。**

[本地看板](../site/index.html)使用 48 条 CPU、32 条 DCU 实测记录。固定种子合成权重，只能说明这些工作负载的运行表现。端到端耗时包含输入传输、前向、输出回传及同步，未计网络和服务排队。p50 是中位数，p95 是第 95 百分位。百分比按未舍入的 FP32 数值计算。

| 场景 | 已核实证据与脱敏行 | 建议与回退 |
|---|---|---|
| MiniLM 单请求 | seq=128、b=1、FP32，[R065 / R017](../site/index.html?ids=R065,R017) 的 DCU 与 CPU 32 线程 p50 分别为 3.97 ms 和 19.24 ms | 优先验证 DCU。用线上输入复测排队与传输后再承诺时延 |
| CPU 尾延迟 | 同场景 [R005 / R017](../site/index.html?ids=R005,R017)，16 → 32 线程，p50 从 22.01 降至 19.24 ms，p95 从 22.09 升至 124.71 ms，达到 5.6× | 以 16 线程作对照。扩线程前复测 p95，超预算就回退 |
| ResNet-18 | b=1，[R037 / R041](../site/index.html?ids=R037,R041) 的 CPU 16 与 32 线程 p50 分别为 18.00 ms、119.02 ms，相差 6.6× | 按模型定线程。这组差距仅指中位数 |
| DCU 批处理 | [b=1](../site/index.html?device=DCU&batch_size=1) 和 [b=4](../site/index.html?device=DCU&batch_size=4) 四组 FP16 的 p50 均更慢。b=64 有 3/4 组更快，显存节省 16.8%–45.0%，见 [R056 / R068、R060 / R072、R076 / R080](../site/index.html?ids=R056,R068,R060,R072,R076,R080) | 仅在实测获益且精度达标时启用 FP16，否则回退 FP32 |
| 常驻反例 | MiniLM seq=32、b=64，[R064 / R052](../site/index.html?ids=R064,R052) 从 FP32 切到 FP16，p50 从 9.0234 增至 9.6215 ms，慢 6.6%，峰值显存从 110.34 增至 127.80 MiB，增加 15.8% | 这组保留 FP32，避免按批量统一切换 |

## 精度与发版

DCU 实测精度边界如下，投产还需用任务数据单独确认容差。

| 精度 | max_abs_diff 上界 | cos 下界 |
|---|---:|---:|
| FP32 | 3.53e-05 | 0.99999998 |
| FP16 | 2.90e-04 | 0.99999974 |

选型后冻结模型、输入、批量、设备、精度、线程和运行环境版本，再冻结预算。构建号放在 version 中。示例策略只检查 p95，允许增加 10%。执行下列合成演示，候选从 10 增至 12 ms，预期 FAIL，退出码 1。

```sh
heterobench gate --baseline tests/fixtures/baseline.json --candidate tests/fixtures/regressed.json --policy policies/regression.json --json
```

PASS（0）才放行。FAIL（1）按检查项定位退化并回滚，INVALID（2）先修复输入和配对，再重新比较。另见[分组卷积排查记录](cases/dcu_depth_conv.md)。

## 仅本地预览

双击 `site/index.html` 即可离线查看全部 80 组实测。点击「16→32 线程 P95 反转对照（5 行）」可比较相同输入和批量的 CPU 与 DCU 记录。点击编号展开 JSON，复制链接可回放筛选。只有持有原始记录时才运行 `heterobench export` 重建公开表、内联数据和共享样式。导出前后扫描站点，R1–R3 对应固定规则，R4 为补充模式，R5 为私有禁词，R0 表示无法完成校验，L 表示行号，0 表示无法定位。仍须人工复核公开包。

## 25 ms 客户试点案例（MiniLM `seq=128, b=1, FP32, end_to_end`）

按 `site/data/records.json` 中的 P95 判断是否达标。

| 记录 | 配置 | p50_ms | p95_ms | P95 ≤ 25 ms |
| --- | --- | ---: | ---: | --- |
| R029 | CPU 8T | 32.7148 | 36.4015 | 否 |
| R005 | CPU 16T | 22.0085 | 22.0929 | 是 |
| R017 | CPU 32T | 19.2443 | 124.7127 | 否 |
| R065 | DCU | 3.9689 | 4.9663 | 是 |

**先用现有 CPU 16 线程试点**，P95 余量为 `25 - 22.0929 = 2.9071 ms`（约 2.91 ms）。加到 32 线程虽降低了 P50，P95 却超标。若 SLA 收紧至 10 ms，四组中仅 DCU 达标。

本次使用合成权重，`end_to_end` 未计入服务排队和网络开销。上线前须用真实权重和目标并发量复测完整服务链路的 P95。另见[缺失精度记录 fail-open 修复案例](cases/parity_missing_fail_open.md)。

### 可复核 SQL（CPU 16 vs 32 线程配对）

将同一 JSON 的 80 行按原字段名载入 SQLite 表 `records`。先检查组合键，结果为 `duplicate_groups = 0`，避免重复行放大配对数。

```sql
SELECT COUNT(*) AS duplicate_groups
FROM (
    SELECT 1 FROM records
    GROUP BY model, seq_len_or_input_shape, batch_size, device,
             precision, threads, runtime_env_key
    HAVING COUNT(*) > 1
) AS duplicates;
```

以 16 线程为基准，在相同负载、精度和运行环境下比较 32 线程。共配对 16 组，其中 13 组 P50 下降，12 组 P95 上升，两项独立计数。

```sql
SELECT COUNT(*) AS paired_cnt,
       SUM(CASE WHEN b.p50_ms < a.p50_ms THEN 1 ELSE 0 END) AS p50_down_cnt,
       SUM(CASE WHEN b.p95_ms > a.p95_ms THEN 1 ELSE 0 END) AS p95_up_cnt
FROM records AS a
JOIN records AS b
  ON a.model = b.model
 AND a.seq_len_or_input_shape = b.seq_len_or_input_shape
 AND a.batch_size = b.batch_size
 AND a.precision = b.precision
 AND a.runtime_env_key = b.runtime_env_key
WHERE a.device = 'CPU' AND a.threads = 16
  AND b.device = 'CPU' AND b.threads = 32;
```
