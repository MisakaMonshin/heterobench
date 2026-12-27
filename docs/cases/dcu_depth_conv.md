# DCU 分组卷积超时：独立合成最小复现记录

**状态：独立合成最小复现（仅限以下环境组合，根因未外推为驱动/库全局结论）**

在单卡 16 GiB 级国产 DCU（`PyTorch 2.1.0`、`DTK 24.04`、`HIP 5.7.24164`）及 `MIOPEN_FIND_MODE=3` 环境变量下，单个纯合成 `torch.nn.Conv2d(40, 40, kernel_size=5, padding=2, groups=4, bias=True)` 层在输入 `[1, 40, 400, 600]`（`FP32`）上启用默认后端（`torch.backends.cudnn.enabled = True`）时超过 `120 s` 子进程超时仍未返回；仅切换 `torch.backends.cudnn.enabled = False` 后同算子、同权重、同输入顺利完成，且相对 CPU FP32 参考的最大绝对误差为 `2.384e-06`（零非有限值）。

## 环境与复现配置

| 维度 | 配置 |
| --- | --- |
| 硬件 | 单卡 16 GiB 级国产 DCU |
| 软件栈 | `PyTorch 2.1.0`、`DTK 24.04`、`HIP 5.7.24164`（Python 3.10） |
| 关键环境变量 | `MIOPEN_FIND_MODE=3`、`MIOPEN_DISABLE_CACHE=1`、每模式独立临时 `MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` |
| 算子与输入 | `nn.Conv2d(40, 40, kernel_size=5, padding=2, groups=4, bias=True)`，`float32`，输入 `(1, 40, 400, 600)`，`seed=42` |
| 隔离方式 | 两个独立子进程分别设置 `cudnn_off` / `cudnn_on`，各限 `120 s` 超时 |

## A/B 对照实测结果

| 对照分支 | `cudnn.enabled` | 退出状态 | 子进程总耗时（含冷导入） | 首次前向耗时 | 相对 CPU FP32 `max_abs_diff` | `non_finite` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cudnn_off` | `False` | `0`（完成） | `80.86 s` | `7833.97 ms` | `2.384e-06` | `0` |
| `cudnn_on` | `True` | `TIMEOUT` | `120.22 s`（被终止） | 未完成 | — | — |

> 注：该环境下冷导入 `torch` 本身约需数十秒；因此仅记录子进程墙钟时间与首次前向耗时，不将首次前向当成稳态吞吐，也不将 `120 s` 超时外推为必然永久死锁。`cudnn_off` 结果中 `torch` 报告 `numpy` 不可用告警仅影响默认设备提示，不影响张量数值对照（误差通过 `torch.Tensor` 逐元素计算）。

## 最小复现要点

```python
import torch, torch.nn as nn

torch.manual_seed(42)
x_cpu = torch.randn(1, 40, 400, 600, dtype=torch.float32)
conv_cpu = nn.Conv2d(40, 40, kernel_size=5, padding=2, groups=4, bias=True).eval()
with torch.no_grad():
    y_cpu = conv_cpu(x_cpu)

torch.backends.cudnn.enabled = False  # 改为 True 即可对照超时分支
conv = nn.Conv2d(40, 40, kernel_size=5, padding=2, groups=4, bias=True).eval()
conv.load_state_dict(conv_cpu.state_dict())
conv, x = conv.cuda(), x_cpu.cuda()
torch.cuda.synchronize()
with torch.no_grad():
    y = conv(x)
torch.cuda.synchronize()
max_abs_diff = float((y.cpu() - y_cpu).abs().max().item())
```

## 工程绕行与恢复边界

- **局部绕行**：仅在受影响任务进程中设置 `torch.backends.cudnn.enabled = False`，避免改写全局环境配置；绕行后须在目标输入上完成 CPU FP32 数值对照与端到端 `p50`/`p95` 回归校验。
- **不外推边界**：本记录仅证实该单算子与上述软件栈/环境变量组合下的可复现超时及绕行等价性，不构成对其他算子、版本、驱动或 `MIOPEN_FIND_MODE` 取值的通用性能建议，也未排查底层 kernel 实现细节。
- **恢复条件**：升级 DTK / PyTorch 后，须用相同合成脚本验证 `cudnn_on` 在独立超时预算内多次完成，且满足精度容差与尾延迟门禁后，再关闭绕行开关。
- **脱敏说明**：本记录仅使用固定种子合成随机张量，不含业务样本、主机名、端口、用户名或调度队列信息。对照关联见[真实硬件结果](../REAL_HARDWARE_RESULTS.md)与[产品选型指南](../PRODUCT_DECISION_GUIDE.md)。
