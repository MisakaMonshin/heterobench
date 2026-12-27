# Hygon CPU and DCU inference results

**The DCU was faster in FP32 even at batch 1, including host transfers.** Across four workloads and four batch sizes, it beat the lowest CPU median latency at each point in both timing modes. All eight workload–mode pairs classified as `accelerator_always_faster`. The analyzer reports `discrete_batch_size=1` because the DCU led from the first measured batch. **No crossover was observed.**

## Batch 1 with transfers included

Each row compares FP32 end-to-end p50 latency with the fastest CPU thread count for that workload. Speedup is CPU p50 divided by DCU p50.

| Workload | CPU threads | CPU (ms) | DCU (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| MiniLM, 32 tokens | 16 | 8.631 | 3.991 | 2.16× |
| MiniLM, 128 tokens | 32 | 19.244 | 3.969 | 4.85× |
| MiniLM, 256 tokens | 32 | 35.375 | 3.977 | 8.89× |
| ResNet-18, 224 × 224 | 16 | 18.004 | 4.145 | 4.34× |

## CPU thread scaling and tail latency

Increasing CPU threads from 16 to 32 lowered end-to-end p50 in **13 of 16** cases but raised p95 in **12 of 16**. At batch 1, p95 rose for every workload. For MiniLM at 128 tokens, the median fell from 22.009 to 19.244 ms while p95 jumped from 22.093 to 124.713 ms.

The regression is consistent with thread contention or oversubscription. The timings alone cannot establish the cause. For a latency budget, compare p95 at both settings. At batch 64, for example, 32 threads improved both percentiles for three of the four workloads.

## DCU precision and peak memory

At batches 1 and 4, FP16 had higher end-to-end p50 than FP32 for all four workloads. Casting, autocast and kernel launch costs may contribute at small batches. At batch 16, only ResNet-18 was faster in FP16.

At batch 64, **three workloads ran faster and saved 16.8%–45.0% peak VRAM** in FP16. MiniLM at 32 tokens still took 6.6% longer and used 15.8% more memory. Percentages below use FP32 as the baseline.

| Batch 64 | FP32 p50 (ms) | FP16 p50 (ms) | Latency change | FP32 peak (MiB) | FP16 peak (MiB) | VRAM change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniLM, 32 tokens | 9.023 | 9.621 | +6.6% | 110.34 | 127.80 | +15.8% |
| MiniLM, 128 tokens | 34.603 | 31.080 | −10.2% | 242.56 | 201.79 | −16.8% |
| MiniLM, 256 tokens | 60.127 | 55.989 | −6.9% | 590.86 | 394.52 | −33.2% |
| ResNet-18, 224 × 224 | 27.349 | 23.828 | −12.9% | 510.68 | 280.71 | −45.0% |

## H2D/D2H transfer overhead

`model_only` times the forward pass with inputs already on the device. `end_to_end` includes host-to-device input transfer, the forward pass, device-to-host output transfer and synchronization. The estimated overhead share is `100 × (end_to_end p50 − model_only p50) / end_to_end p50`. The two loops run separately, so the gap also captures input conversion and timing variation. It cannot isolate either transfer direction.

| Workload | Batch 1 FP32 | Batch 1 FP16 | Batch 64 FP32 | Batch 64 FP16 |
| --- | ---: | ---: | ---: | ---: |
| MiniLM, 32 tokens | 3.31% | 1.60% | 1.29% | 1.49% |
| MiniLM, 128 tokens | 2.80% | 1.60% | 0.41% | 0.41% |
| MiniLM, 256 tokens | 2.74% | 2.44% | 0.30% | 0.53% |
| ResNet-18, 224 × 224 | 4.58% | 6.29% | 13.99% | 27.14% |

For ResNet-18 FP16 at batch 64, the gap was 6.467 ms out of 23.828 ms. At the same batch size, every MiniLM configuration spent under 1.5% of its end-to-end median on this overhead estimate.

## Numerical parity

All **80 records** reported `non_finite_count=0` and passed the applicable tolerance against a CPU FP32 reference. The runner checks up to the first 4,096 flattened output values per case.

| Target | Records | Largest absolute difference | Lowest cosine similarity | Check passed |
| --- | ---: | ---: | ---: | --- |
| CPU FP32 | 48 | 0.00e+00 | 1.00000000 | `allclose_1e4` |
| DCU FP32 | 16 | 3.53e-05 | 0.99999998 | `allclose_1e4` |
| DCU FP16 | 16 | 2.90e-04 | 0.99999974 | `allclose_1e3` |

## Test conditions and limits

| Backend | Hardware | Linux kernel | Python | PyTorch | Accelerator stack |
| --- | --- | --- | --- | --- | --- |
| CPU | Hygon C86 7285, 32 logical cores, 125.66 GiB RAM | 3.10.0-957.el7.x86_64 | 3.12.6 | 2.3.1+cpu | — |
| DCU | Hygon C86 7185 32-core host with one 16 GB Hygon DCU (Device 66a1, 15.98 GiB VRAM) | 3.10.0-957.el7.x86_64 | 3.10.18 | 2.1.0 | DTK 24.04, HIP 5.7.24164 |

- Both systems ran real inference with deterministic synthetic weights (`seed=42`), 10 warmups and 100 timed iterations per mode. These measurements compare the two hardware and software configurations. They do not establish pretrained model accuracy or isolate hardware from runtime differences.
- Batches were 1, 4, 16 and 64 for MiniLM at 32, 128 and 256 tokens and ResNet-18 with input shape `[3, 224, 224]`. CPU FP32 used 8, 16 and 32 threads. Both DCU precisions used one host thread.
- **Excluded CPU sweep** — The CPU `t=1` sweep exceeded 2 hours 50 minutes with **0 completed files**. It contributed no measurements. The [cluster quickstart](CLUSTER_QUICKSTART.md) explains how to run the multi-core configurations first.

## Complete measurements

The table preserves all 80 records at their reported precision. The summary ratios above use these rounded values. `seq` is the token count for MiniLM and the image side length for ResNet-18. Latencies are milliseconds per batch. `e2e_tps` is samples per second based on mean end-to-end latency. `max_diff` and `cos` report maximum absolute difference and minimum cosine similarity. `vram_mib` is peak allocated device memory in MiB, with `-` for CPU.

| backend | model | seq | prec | threads | batch | model_p50_ms | model_p95_ms | e2e_p50_ms | e2e_p95_ms | e2e_tps | max_diff | cos | vram_mib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu | minilm | 32 | fp32 | 8 | 1 | 10.679 | 10.750 | 10.660 | 10.724 | 93.7 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 16 | 1 | 8.618 | 9.444 | 8.631 | 8.863 | 106.7 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 32 | 1 | 78.832 | 88.426 | 79.443 | 94.802 | 12.4 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 32 | fp16 | 1 | 1 | 6.776 | 7.047 | 6.886 | 7.202 | 142.8 | 4.82e-05 | 0.99999994 | 107.43 |
| dcu | minilm | 32 | fp32 | 1 | 1 | 3.859 | 4.238 | 3.991 | 4.386 | 244.9 | 3.13e-05 | 0.99999998 | 86.46 |
| cpu | minilm | 32 | fp32 | 8 | 4 | 28.578 | 28.803 | 28.638 | 28.881 | 138.3 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 16 | 4 | 19.545 | 20.102 | 19.532 | 19.864 | 204.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 32 | 4 | 17.912 | 54.836 | 25.325 | 137.162 | 58.4 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 32 | fp16 | 1 | 4 | 6.974 | 7.346 | 7.119 | 7.532 | 549.4 | 5.42e-05 | 0.99999994 | 108.21 |
| dcu | minilm | 32 | fp32 | 1 | 4 | 3.920 | 4.396 | 4.012 | 4.501 | 967.5 | 2.98e-05 | 0.99999998 | 87.59 |
| cpu | minilm | 32 | fp32 | 8 | 16 | 94.455 | 97.525 | 94.174 | 114.600 | 164.4 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 16 | 16 | 55.267 | 56.147 | 55.180 | 55.755 | 284.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 32 | 16 | 42.047 | 149.720 | 38.702 | 160.255 | 287.7 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 32 | fp16 | 1 | 16 | 6.971 | 7.495 | 7.113 | 7.692 | 2165.5 | 7.30e-05 | 0.99999994 | 113.23 |
| dcu | minilm | 32 | fp32 | 1 | 16 | 3.920 | 4.496 | 4.039 | 4.638 | 3819.8 | 3.46e-05 | 0.99999998 | 92.14 |
| cpu | minilm | 32 | fp32 | 8 | 64 | 350.525 | 394.775 | 350.431 | 390.225 | 178.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 16 | 64 | 189.483 | 247.844 | 189.904 | 258.044 | 324.5 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 32 | fp32 | 32 | 64 | 135.974 | 269.204 | 130.537 | 290.766 | 407.1 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 32 | fp16 | 1 | 64 | 9.478 | 10.070 | 9.621 | 10.479 | 6552.6 | 6.51e-05 | 0.99999993 | 127.80 |
| dcu | minilm | 32 | fp32 | 1 | 64 | 8.907 | 9.555 | 9.023 | 9.753 | 7010.6 | 3.53e-05 | 0.99999998 | 110.34 |
| cpu | minilm | 128 | fp32 | 8 | 1 | 32.937 | 37.660 | 32.715 | 36.401 | 30.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 16 | 1 | 22.037 | 22.137 | 22.009 | 22.093 | 45.4 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 32 | 1 | 19.420 | 67.222 | 19.244 | 124.713 | 30.4 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 128 | fp16 | 1 | 1 | 6.760 | 7.727 | 6.870 | 7.871 | 139.9 | 5.01e-05 | 0.99999995 | 108.32 |
| dcu | minilm | 128 | fp32 | 1 | 1 | 3.858 | 4.851 | 3.969 | 4.966 | 241.1 | 2.73e-05 | 0.99999999 | 88.65 |
| cpu | minilm | 128 | fp32 | 8 | 4 | 105.801 | 123.944 | 105.984 | 130.772 | 36.6 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 16 | 4 | 60.052 | 60.404 | 60.119 | 60.495 | 66.5 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 32 | 4 | 42.689 | 163.715 | 43.687 | 153.773 | 59.7 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 128 | fp16 | 1 | 4 | 6.993 | 7.337 | 7.138 | 7.521 | 547.3 | 5.62e-05 | 0.99999995 | 113.19 |
| dcu | minilm | 128 | fp32 | 1 | 4 | 3.984 | 4.305 | 4.105 | 4.448 | 955.5 | 2.28e-05 | 0.99999999 | 95.86 |
| cpu | minilm | 128 | fp32 | 8 | 16 | 405.916 | 444.186 | 407.187 | 434.843 | 39.3 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 16 | 16 | 229.484 | 300.314 | 228.857 | 297.681 | 67.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 32 | 16 | 172.643 | 345.640 | 178.790 | 369.124 | 74.6 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 128 | fp16 | 1 | 16 | 11.843 | 12.429 | 11.972 | 12.086 | 1334.8 | 5.51e-05 | 0.99999995 | 130.51 |
| dcu | minilm | 128 | fp32 | 1 | 16 | 10.696 | 10.759 | 10.802 | 10.898 | 1477.1 | 2.76e-05 | 0.99999999 | 125.20 |
| cpu | minilm | 128 | fp32 | 8 | 64 | 1590.366 | 1632.836 | 1590.864 | 1660.344 | 40.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 16 | 64 | 926.003 | 1004.795 | 922.214 | 1003.040 | 68.4 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 128 | fp32 | 32 | 64 | 697.425 | 843.000 | 706.395 | 825.384 | 89.6 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 128 | fp16 | 1 | 64 | 30.954 | 31.522 | 31.080 | 31.999 | 2047.7 | 5.68e-05 | 0.99999995 | 201.79 |
| dcu | minilm | 128 | fp32 | 1 | 64 | 34.462 | 35.383 | 34.603 | 34.863 | 1847.4 | 2.71e-05 | 0.99999999 | 242.56 |
| cpu | minilm | 256 | fp32 | 8 | 1 | 69.386 | 71.492 | 69.309 | 70.035 | 14.4 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 16 | 1 | 44.295 | 44.731 | 43.812 | 44.280 | 22.8 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 32 | 1 | 34.681 | 150.864 | 35.375 | 159.021 | 14.7 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 256 | fp16 | 1 | 1 | 6.716 | 7.674 | 6.884 | 7.750 | 139.0 | 5.17e-05 | 0.99999995 | 109.45 |
| dcu | minilm | 256 | fp32 | 1 | 1 | 3.868 | 4.235 | 3.977 | 4.360 | 245.7 | 1.98e-05 | 0.99999999 | 94.49 |
| cpu | minilm | 256 | fp32 | 8 | 4 | 239.234 | 240.227 | 239.705 | 242.982 | 16.7 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 16 | 4 | 150.297 | 178.928 | 150.475 | 166.229 | 26.2 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 32 | 4 | 138.978 | 217.128 | 132.129 | 256.377 | 26.5 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 256 | fp16 | 1 | 4 | 9.183 | 9.644 | 9.344 | 9.947 | 424.6 | 5.84e-05 | 0.99999995 | 125.37 |
| dcu | minilm | 256 | fp32 | 1 | 4 | 6.139 | 6.497 | 6.278 | 6.870 | 626.8 | 2.23e-05 | 0.99999999 | 117.63 |
| cpu | minilm | 256 | fp32 | 8 | 16 | 915.726 | 954.175 | 919.814 | 945.094 | 17.4 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 16 | 16 | 508.679 | 527.313 | 510.015 | 594.282 | 30.6 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 32 | 16 | 382.141 | 533.263 | 375.058 | 583.526 | 39.3 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 256 | fp16 | 1 | 16 | 18.335 | 18.430 | 18.457 | 19.401 | 862.4 | 5.94e-05 | 0.99999995 | 177.97 |
| dcu | minilm | 256 | fp32 | 1 | 16 | 17.219 | 17.346 | 17.342 | 17.859 | 920.4 | 2.69e-05 | 0.99999999 | 212.27 |
| cpu | minilm | 256 | fp32 | 8 | 64 | 3817.038 | 3908.607 | 3760.446 | 3800.620 | 17.0 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 16 | 64 | 2074.838 | 2156.409 | 2092.566 | 2178.465 | 30.5 | 0.00e+00 | 1.00000000 | - |
| cpu | minilm | 256 | fp32 | 32 | 64 | 1477.394 | 1661.581 | 1508.991 | 1650.546 | 42.3 | 0.00e+00 | 1.00000000 | - |
| dcu | minilm | 256 | fp16 | 1 | 64 | 55.695 | 56.364 | 55.989 | 56.240 | 1143.1 | 5.52e-05 | 0.99999995 | 394.52 |
| dcu | minilm | 256 | fp32 | 1 | 64 | 59.944 | 60.151 | 60.127 | 60.435 | 1064.0 | 2.38e-05 | 0.99999999 | 590.86 |
| cpu | resnet18 | 224 | fp32 | 8 | 1 | 25.473 | 25.992 | 25.471 | 25.914 | 38.9 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 16 | 1 | 18.102 | 18.642 | 18.004 | 18.331 | 55.3 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 32 | 1 | 115.078 | 135.041 | 119.021 | 133.188 | 9.5 | 0.00e+00 | 1.00000000 | - |
| dcu | resnet18 | 224 | fp16 | 1 | 1 | 4.145 | 4.415 | 4.423 | 4.732 | 222.0 | 1.87e-04 | 0.99999980 | 27.23 |
| dcu | resnet18 | 224 | fp32 | 1 | 1 | 3.955 | 4.186 | 4.145 | 4.406 | 237.5 | 5.00e-08 | 1.00000000 | 51.97 |
| cpu | resnet18 | 224 | fp32 | 8 | 4 | 84.739 | 86.682 | 85.443 | 86.560 | 46.6 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 16 | 4 | 49.676 | 53.307 | 49.724 | 50.454 | 80.0 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 32 | 4 | 80.631 | 169.150 | 42.286 | 168.767 | 51.8 | 0.00e+00 | 1.00000000 | - |
| dcu | resnet18 | 224 | fp16 | 1 | 4 | 4.083 | 4.663 | 4.781 | 5.398 | 807.3 | 2.60e-04 | 0.99999974 | 39.31 |
| dcu | resnet18 | 224 | fp32 | 1 | 4 | 3.824 | 4.250 | 4.233 | 4.684 | 920.6 | 7.00e-08 | 1.00000000 | 74.55 |
| cpu | resnet18 | 224 | fp32 | 8 | 16 | 305.957 | 320.911 | 307.150 | 312.736 | 51.9 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 16 | 16 | 174.303 | 183.198 | 172.982 | 177.163 | 92.0 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 32 | 16 | 124.491 | 204.233 | 131.414 | 274.660 | 103.9 | 0.00e+00 | 1.00000000 | - |
| dcu | resnet18 | 224 | fp16 | 1 | 16 | 5.493 | 5.584 | 7.342 | 7.602 | 2165.7 | 2.90e-04 | 0.99999974 | 87.59 |
| dcu | resnet18 | 224 | fp32 | 1 | 16 | 6.907 | 6.923 | 8.080 | 8.156 | 1971.7 | 6.00e-08 | 1.00000000 | 163.19 |
| cpu | resnet18 | 224 | fp32 | 8 | 64 | 1253.861 | 1275.755 | 1245.754 | 1292.724 | 51.2 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 16 | 64 | 760.321 | 787.148 | 742.010 | 776.021 | 86.0 | 0.00e+00 | 1.00000000 | - |
| cpu | resnet18 | 224 | fp32 | 32 | 64 | 557.521 | 659.217 | 556.296 | 657.556 | 111.8 | 0.00e+00 | 1.00000000 | - |
| dcu | resnet18 | 224 | fp16 | 1 | 64 | 17.361 | 17.387 | 23.828 | 24.114 | 2678.8 | 2.25e-04 | 0.99999979 | 280.71 |
| dcu | resnet18 | 224 | fp32 | 1 | 64 | 23.523 | 23.553 | 27.349 | 27.727 | 2333.6 | 7.00e-08 | 1.00000000 | 510.68 |
