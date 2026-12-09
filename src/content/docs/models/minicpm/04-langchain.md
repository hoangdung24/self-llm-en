---
title: "MiniCPM-2B-chat LangChain Integration"
description: "Wrap a locally deployed MiniCPM-2B-chat in a custom LangChain LLM class and call it."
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
pip install modelscope transformers sentencepiece accelerate langchain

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

To build LLM applications easily, we need to define a custom LLM class on top of the locally deployed MiniCPM-2B-chat, and connect MiniCPM-2B-chat to the LangChain framework. After you finish the custom LLM class, you can call the LangChain interface in a fully consistent way, with no need to think about differences in the underlying model calls.

A custom LLM class on top of the locally deployed MiniCPM-2B-chat is not complex. We only need to inherit a subclass from the LangChain.llms.base.LLM class and override the constructor and the _call function:


```python
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch

class MiniCPM_LLM(LLM):
    # Custom LLM class based on local InternLM
    tokenizer : AutoTokenizer = None
    model: AutoModelForCausalLM = None

    def __init__(self, model_path :str):
        # model_path: InternLM model path
        # Initialize the model from local
        super().__init__()
        print("正在从本地加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True,torch_dtype=torch.bfloat16,  device_map="auto")
        self.model = self.model.eval()
        print("完成本地模型的加载")

    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any):
        # Get the output through the model
        responds, history = self.model.chat(self.tokenizer, prompt, temperature=0.5, top_p=0.8, repetition_penalty=1.02)
        return responds
        
    @property
    def _llm_type(self) -> str:
        return "MiniCPM_LLM"
```

## Call

Then you can use it just like any other langchain large model function.

```python
llm = MiniCPM_LLM('/root/autodl-tmp/OpenBMB/MiniCPM-2B-sft-fp32')

llm('你好')
```

As shown below:

![Screenshot of the LangChain call result](/images/minicpm/image-10.webp)
