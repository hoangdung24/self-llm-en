---
title: "InternLM2-7B-chat LangChain Integration"
description: "Wrap a local InternLM2-7B-chat model in a custom LangChain LLM class and call it from Python."
---

InternLM2 is the second generation of the Shusheng Puyu large model. It releases open source 7 billion parameter base and chat models for practical use, called InternLM2-Chat-7B. The model has these features:

- It effectively supports an extra long context of 200 thousand words. The model nearly perfectly performs long text "needle in a haystack" on a 200 thousand word input. Its performance on long text tasks such as LongBench and L-Eval also reaches the leading level among open source models. You can try the 200 thousand word extra long context inference with LMDeploy.
- Overall performance improves in all areas. Each capability dimension improves fully compared to the previous generation. Gains in reasoning, math, code, chat experience, instruction following, and creative writing are especially notable. Overall performance reaches the leading level of open source models of the same size. On key capability tests, InternLM2-Chat-20B can match or even exceed ChatGPT (GPT-3.5).
- Code interpreter and data analysis. With a code interpreter, InternLM2-Chat-20B can reach a level similar to GPT-4 on GSM8K and MATH. Based on strong abilities in math and tools, InternLM2-Chat provides practical data analysis.
- Upgraded tool calling. Based on stronger and more general instruction understanding, tool selection, and result reflection, the new model supports building complex agents more reliably. It supports effective multi turn calls to tools and completes complex tasks.

## Environment preparation

Rent a machine with a 3090 or similar GPU with 24G of memory on the autodl platform. In the image selection, choose PyTorch-->2.0.0-->3.8(ubuntu20.04)-->11.8, as shown below.

![Screenshot of the machine configuration options](/images/internlm2/1.webp)
Next, open the JupyterLab of the server you just rented, and open a terminal to start environment setup, model download, and the run demo.

Change the pip source to speed up downloads, then install the dependency packages.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.11.0
pip install transformers==4.37.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
pip install transformers_stream_generator==0.0.4
pip install langchain
pip install protobuf
```

## Model download

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path of the model.

Create a model_download.py file in the /root/autodl-tmp path and enter the content below. Save the file right after pasting, as shown below. Then run `python /root/autodl-tmp/model_download.py` to start the download. The model is 14GB in size, and the download takes about 2 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('Shanghai_AI_Laboratory/internlm2-chat-7b', cache_dir='/root/autodl-tmp', revision='master')
```

## Code preparation

To build an LLM application easily, we need to define a custom LLM class based on the locally deployed InternLM2-LM. This connects InternLM2 into the LangChain framework. After you finish the custom LLM class, you can call the LangChain interface in a fully consistent way, with no need to care about differences in the underlying model calls.

Defining a custom LLM class based on a locally deployed InternLM2 is not complex. We only need to inherit a subclass from the LangChain.llms.base.LLM class and rewrite the constructor and the _call function:

```python
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, LlamaTokenizerFast
import torch

class InternLM2_LLM(LLM):
    # Custom LLM class based on local Qwen2
    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None
        
    def __init__(self, mode_name_or_path :str):

        super().__init__()
        print("正在从本地加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.float16, trust_remote_code=True).cuda()
        self.model = self.model.eval()
        print("完成本地模型的加载")
        
    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any):

        response, history = self.model.chat(self.tokenizer, prompt, history=[])
        
        return response
    @property
    def _llm_type(self) -> str:
        return "InternLM2_LLM"
```

In the class definition above, we rewrite the constructor and the _call function. For the constructor, we load the locally deployed InternLM2 model at the start of object instantiation. This avoids the long time of reloading the model on every call. The _call function is the core function of the LLM class. LangChain calls this function to call the LLM. In this function, we call the chat method of the instantiated model to call the model and return the result.

In the whole project, we wrap the code above as LLM.py. Later we import the custom LLM class directly from that file.

## Running the code

Then you can use it just like any other LangChain large model feature.

```python
from LLM import InternLM2_LLM

llm = InternLM2_LLM(mode_name_or_path = "/root/autodl-tmp/Shanghai_AI_Laboratory/internlm2-chat-7b")
llm("你是谁")
```
