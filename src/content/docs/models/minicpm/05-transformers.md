---
title: "MiniCPM-2B-chat Transformers Deployment and Serving"
description: "Load MiniCPM-2B-chat with Transformers and run a chat call from a Python script."
---

## MiniCPM-2B-chat Introduction

MiniCPM is a series of on-device large models released by ModelBest and the Natural Language Processing Lab of Tsinghua University. The main language model MiniCPM-2B has only 2.4 billion (2.4B) non-embedding parameters.

After SFT, MiniCPM is close to Mistral-7B on public comprehensive benchmarks (with better Chinese, math, and code skills). Its overall performance beats Llama2-13B, MPT-30B, Falcon-40B, and other models.
After DPO, on MTBench, the benchmark closest to real user experience, MiniCPM-2B also beats Llama2-70B-Chat, Vicuna-33B, Mistral-7B-Instruct-v0.1, Zephyr-7B-alpha, and many other representative open-source models.
Built on MiniCPM-2B, the on-device multimodal model MiniCPM-V reaches the best overall performance among models of the same scale. It beats existing multimodal models built on Phi-2, and on some benchmarks it matches or beats 9.6B Qwen-VL-Chat.
After Int4 quantization, MiniCPM can run inference on a phone. Its streaming output speed is slightly higher than human speech speed. MiniCPM-V also supports multimodal model deployment on a phone.
One 1080/2080 card can do efficient parameter fine-tuning. One 3090/4090 card can do full parameter fine-tuning. One machine can train MiniCPM continuously, so the cost of secondary development is low.

## Environment Setup
On the autodl platform, rent a machine with a **single 3090 or similar card with 24G** of memory. Select the image PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1 as shown below.
Next, open the JupyterLab of the rented server and open a terminal there to start environment setup, model download, and the run demo.
![Screenshot of the machine configuration options](/images/minicpm/image-1.webp)

Next, open the `JupyterLab` of the rented server and open a terminal there to start environment setup, model download, and running the `demo`.

Change the pip source and install dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install modelscope transformers sentencepiece accelerate 

MAX_JOBS=8 pip install flash-attn --no-build-isolation
```

> Note: the flash-attn install is slow. It takes about ten minutes.

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first parameter is the model name. The `cache_dir` parameter is the model download path.

Create a `download.py` file under `/root/autodl-tmp` and enter the content below. Save the file after you paste the code, as shown below. Then run `python /root/autodl-tmp/download.py` to start the download. The model size is 10 GB, so the download takes about 5 to 10 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('OpenBMB/MiniCPM-2B-sft-fp32', cache_dir='/root/autodl-tmp', revision='master')
```

## Code Preparation

Create a trains.py file under /root/autodl-tmp and enter the content below.
```python
from transformers import AutoModelForCausalLM, AutoTokenizer  # Import the needed classes from the transformers library
import torch  # Import the torch library for deep learning operations

torch.manual_seed(0)  # Set the random seed to make results reproducible

# Define the model path
path = '/root/autodl-tmp/OpenBMB/MiniCPM-2B-sft-fp32'

# Load the tokenizer from the model path.
tokenizer = AutoTokenizer.from_pretrained(path)

# Load the model from the model path. Set bfloat16 precision to optimize performance and deploy the model to a CUDA GPU. trust_remote_code=True allows loading remote code.
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map='cuda', trust_remote_code=True)

# Chat with the model. Ask a question and set generation parameters such as temperature, top_p, and repetition_penalty.
responds, history = model.chat(tokenizer, "山东省最高的山是哪座山, 它比黄山高还是矮？差距多少？", temperature=0.5, top_p=0.8, repetition_penalty=1.02)

# Show the generated answer
print(responds)
```
### Deployment

Enter the command below in the terminal to run trains.py. This deploys and serves MiniCPM-2B-chat with Transformers.

```shell
cd /root/autodl-tmp
python trains.py
```
Watch the command line. Wait for the model to load, and it produces a conversation, as shown below.
![Terminal output showing the chat response](/images/minicpm/image-2.webp)
