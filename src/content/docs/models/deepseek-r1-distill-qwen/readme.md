---
title: "DeepSeek-R1-Distill-Qwen Overview"
description: "Introduces the DeepSeek-R1 series and the six dense distilled models released for research."
---

DeepSeek-R1-Zero is a model trained with large-scale reinforcement learning (RL). It does not use supervised fine-tuning (SFT) as a first step, and it performs well at reasoning. Through RL, DeepSeek-R1-Zero naturally develops many strong and interesting reasoning behaviors. However, DeepSeek-R1-Zero has challenges such as endless repetition, poor readability, and language mixing. To fix these problems and further improve reasoning performance, the DeepSeek team introduced DeepSeek-R1. It adds cold-start data before reinforcement learning. DeepSeek-R2 performs on par with OpenAI-o1 in math, code, and reasoning tasks. To support the research community, the DeepSeek team open sourced DeepSeek-R1-Zero, DeepSeek-R1, and six dense models distilled from DeepSeek-R2 that are based on Llama and Qwen. DeepSeek-R1-Distill-Qwen-32B beats OpenAI-o1-mini on many benchmarks, and it reaches state-of-the-art results for dense models.

![Benchmark comparison](/images/deepseek-r1-distill-qwen/benchmark.webp)
