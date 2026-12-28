# 缺失精度记录导致推荐误放行

调用方设置 `max_abs_diff` 后，需要测量结果证明误差在预算内。缺失 `parity` 时误差未知，若让记录参与排名，高吞吐的未验证配置就可能胜出。

## 最小复现

在 `tests/test_analyzer_and_recommend.py` 中复用 `_rec` 构造两条同负载记录。

```python
fast = _rec("cpu", 1, 1.0)
fast.parity = None
verified = _rec("dcu", 1, 2.0, max_diff=1e-5)
run = BenchmarkRun(records=[fast, verified])
result = recommend_config([run], model="minilm", max_abs_diff=1e-3)
```

修复前，[`src/heterobench/analyzer.py` 中的 `recommend_config()`](../../src/heterobench/analyzer.py) 用 `if max_abs_diff is not None and r.parity is not None` 触发检查。第一条记录跳过检查，进入 `feasible` 并被选中。

修复后，`result.optimal is verified`，理由包含 `excluded 1 unverified record(s) missing parity`。若两条都缺失，返回 `optimal=None` 并报告 2 条未验证记录。此时 `alternatives` 仅供排查。

## 判定边界

| 条件 | 处理 |
| --- | --- |
| `max_abs_diff is None` | 仅比较性能，允许缺失精度记录 |
| 已设预算，`parity is None` | 排除，累加 `unverified_count` |
| 已设预算，`non_finite_count > 0`、实测误差非有限或超过预算 | 排除，累加 `parity_failed_count` |
| 非有限值计数为零，实测误差有限且等于预算 | 通过精度检查，包括零预算 |

负数、非有限值和布尔值作为预算时触发 `ValueError`。

## 回归验证

```sh
python -B -m pytest -q tests/test_analyzer_and_recommend.py tests/test_export.py
```
