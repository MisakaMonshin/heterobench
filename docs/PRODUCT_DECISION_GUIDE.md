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

在仓库根目录执行 `python -m http.server --bind localhost --directory site`，打开本机服务首页。表中链接的查询部分也可直接接在首页地址后。点击编号展开 JSON，复制链接可回放筛选。只有持有原始记录时才运行 `heterobench export` 重建公开表。导出前后扫描站点，R1–R3 对应固定规则，R4 为补充模式，R5 为私有禁词，R0 表示无法完成校验，L 表示行号，0 表示无法定位。仍须人工复核公开包。
