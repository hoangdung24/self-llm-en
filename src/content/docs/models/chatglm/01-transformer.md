---
title: "ChatGLM3-6B Transformer Deployment and Serving"
description: "Deploy ChatGLM3-6B with Transformers on AutoDL and run a multi-turn chat demo."
---

## Environment Setup

On the [autodl](https://www.autodl.com/) platform, rent a GPU machine such as a 3090 with 24G of VRAM. Select the image `PyTorch` --> `2.0.0` --> `3.8(ubuntu20.04)` --> `11.8` as shown below.

![Screenshot of the image selection on AutoDL](/images/chatglm/image-1.webp)

Next, open the `JupyterLab` of the server you just rented. Open its terminal to start environment setup, model download, and demo execution.

Change the pip source and install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope
pip install transformers
pip install sentencepiece
```

## Model Download

Use the `snapshot_download` function in `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the download path of the model.

Create a `download.py` file under `/root/autodl-tmp` and put the content below in it. Save the file after you paste the code, as shown below. Then run `python /root/autodl-tmp/download.py` to start the download. The model size is 14 GB. The download takes about 10 to 20 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('ZhipuAI/chatglm3-6b', cache_dir='/root/autodl-tmp', revision='master')
```

## Code Preparation

Create a `trans.py` file under the path /root/autodl-tmp and put the content below in it.

```python
# Use AutoTokenizer and AutoModelForCausalLM from the 'transformer' library in Hugging Face to load the tokenizer and the chat model
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
# Use the local path where the model was downloaded to load it
model_dir = '/root/autodl-tmp/ZhipuAI/chatglm3-6b'
# Load the tokenizer locally. trust_remote_code=True allows downloading model weights and related code from the network
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
# Load the model locally. Use the AutoModelForCausalLM class
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True)
# Move the model to the GPU to speed it up (if a GPU is available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
# Use the evaluation mode of the model to produce a chat reply
model.eval()
# First turn of the chat
response, history = model.chat(tokenizer, "你好", history=[])
print(response)
# Second turn of the chat
response, history = model.chat(tokenizer, "请介绍一下你自己", history=history)
print(response)
# Third turn of the chat
response, history = model.chat(tokenizer, "请帮我使用python语言写一段冒泡排序的代码", history=history)
print(response)
```
### Deployment

Enter the commands below in the terminal to run trans.py. This deploys and serves ChatGLM3-6B with Transformers.

```shell
cd /root/autodl-tmp
python trans.py
```
Watch for `loading checkpoint` in the command line, which means the model is loading. Wait for the model to finish loading and produce a reply, as shown below.
![Screenshot of the chat reply after model loading](/images/chatglm/image-6.webp)
