---
title: "MLX-LM Introduction"
description: "What MLX and MLX-LM are, how MLX-LM differs from vLLM and from plain CPU inference, and when to use each."
---

MLX is a deep learning framework for Apple Silicon chips, released by Apple. Unlike traditional frameworks such as PyTorch, MLX uses the hardware features of the Apple M-series chips. It keeps the data in shared memory, so it does not copy data between the CPU and the GPU. This shared memory architecture makes model inference much more efficient.

## Difference from vLLM

MLX-LM is a library built on the MLX framework. It runs inference for large language models. With MLX-LM you can run a model locally and efficiently on a device with an Apple M-series chip. The architecture differs from inference frameworks such as vLLM.

```bash
# vLLM architecture
┌───────────────────────────────┐
│        Application layer      │
│  OpenAI-compatible API        │
│  (chat / completions)         │
└───────────────▲───────────────┘
                │
┌───────────────┴───────────────┐
│            vLLM               │
│  - Continuous Batching        │
│  - PagedAttention (KV Cache)  │
│  - High concurrency / throughput │
└───────────────▲───────────────┘
                │
┌───────────────┴───────────────┐
│     CUDA / Triton / NCCL      │
└───────────────▲───────────────┘
                │
┌───────────────┴───────────────┐
│        NVIDIA GPU             │
│  A100 / H100 / RTX            │
│  Dedicated VRAM (HBM / GDDR)  │
└───────────────────────────────┘
```

```bash
# MLX-LM architecture
┌───────────────────────────────┐
│        User interface         │
│  CLI / Chat / Script          │
│  (mlx_lm.generate / chat)     │
└───────────────▲───────────────┘
                │
┌───────────────┴───────────────┐
│            mlx-lm             │
│  - Model wrapper              │
│  - 4-bit / 8-bit inference     │
│  - Single user / local        │
└───────────────▲───────────────┘
                │
┌───────────────┴───────────────┐
│              MLX              │
│  - Tensor / Autograd          │
│  - Metal backend              │
└───────────────▲───────────────┘
                │
┌───────────────┴───────────────┐
│        Apple Silicon          │
│  CPU + GPU + NPU              │
│  Unified Memory               │
└───────────────────────────────┘
```

vLLM is improved for NVIDIA GPUs. It fits high-concurrency and high-throughput scenarios. MLX-LM uses the unified memory architecture of Apple Silicon. It fits single-user local inference. On an Apple M-series chip, MLX-LM gives efficient model inference.

The table below compares the two.

| Property | vLLM | MLX-LM |
|--------------------|-------------------------------|-------------------------------|
| Target hardware | NVIDIA GPU | Apple M-series chips |
| Memory architecture | Dedicated VRAM (HBM / GDDR) | Unified Memory |
| Concurrency | High concurrency / high throughput | Single user / local |
| Model quantization | Supported, but you implement it | Native 4-bit / 8-bit inference |
| Framework dependency | CUDA / Triton / NCCL | MLX (Metal backend) |
| Complexity | Higher, you configure the environment and dependencies | Lower, fits fast local deployment |

## Difference from plain CPU inference

The authors ran the Qwen3-8B model on a MacBook Pro with an M3 Max chip and 64 GB of memory. They ran it once with the CPU and once with the MLX framework. The scripts are `models_mlx/qwen3/Qwen3_mlx.py` and `models_mlx/qwen3/Qwen3_transformers.py`. The results are below.

<!-- ![Alt text](figs/qwen3_res_mlx.png) -->

<div align=center>
<img width="600" src="/images/mlx/qwen3_res_trm.webp" alt="Generation speed and peak memory of Qwen3-8B on CPU"/>
<div align=center>Figure 1. Qwen3-8B on CPU</div>
</div>

<div align=center>
<img width="600" src="/images/mlx/qwen3_res_mlx.webp" alt="Generation speed and peak memory of Qwen3-8B with the MLX framework"/>
<div align=center>Figure 2. Qwen3-8B with the MLX framework</div>
</div>

The MLX framework is clearly better than plain CPU inference in both generation speed and peak memory use.
