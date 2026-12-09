---
title: "MiniCPM-2B-chat WebDemo Deployment"
description: "Run the MiniCPM-2B-chat Gradio web demo and reach it through the Autodl proxy."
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
First `clone` the code, and turn on the academic mirror acceleration that the autodl platform includes. For details on academic mirror acceleration, see: https://www.autodl.com/docs/network_turbo/

Run the code below directly in the terminal to finish the academic mirror acceleration, the code `clone`, the pip source change, and the dependency install.

```shell
# Because this accesses github, turn on the autodl academic mirror acceleration
source /etc/network_turbo
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install modelscope transformers sentencepiece accelerate gradio

MAX_JOBS=8 pip install flash-attn --no-build-isolation

# clone the project code
git clone https://github.com/OpenBMB/MiniCPM.git
# Switch to the project path
cd MiniCPM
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

### Run the Web Demo
Enter the code directory and run the demo startup script. Fill in the downloaded model directory after the --model_name_or_path parameter.
```shell
# Start the Demo. Fill the model_path parameter with the model directory you just downloaded.
python demo/hf_based_demo.py --model_path "/root/autodl-tmp/OpenBMB/MiniCPM-2B-sft-fp32"
```
When the startup succeeds, the terminal shows the output below:
![Terminal output after the web demo starts](/images/minicpm/image-5.webp)
## Set Up Proxy Access
On the Autodl container instance page, find Custom Service and download the matching proxy tool.
![Screenshot of the custom service entry](/images/minicpm/image-6.webp)
![Screenshot of the proxy tool download](/images/minicpm/image-7.webp)
Start the proxy tool, copy the matching ssh command and password, set the proxy port to 7860, and click Start Proxy.
![Screenshot of the proxy settings](/images/minicpm/image-8.webp)
After the proxy succeeds, click the link below to access the web-demo.
![Screenshot of the proxy link](/images/minicpm/image-9.webp)
