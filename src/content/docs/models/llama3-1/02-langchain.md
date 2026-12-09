---
title: "Llama 3.1 8B Instruct LangChain Integration"
description: "Wrap a local Llama 3.1 8B Instruct model in a custom LangChain LLM class and call it."
---

## Environment Preparation
This article uses the following base environment:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```
> This article assumes that the learner has installed the Pytorch (cuda) environment above. If not, install it first.

Change the pip source to speed up downloads, then install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.16.1
pip install langchain==0.2.3
pip install transformers==4.43.2
pip install accelerate==0.32.1
```

> Some learners may hit problems when configuring the environment. We prepared a LLaMA3-1 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-llama3.1***


## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the model download path.

Create a file named `model_download.py` and put the content below in it. Save the file after pasting, as shown in the image. Run `python model_download.py` to start the download. The model size is 16 GB. The download takes about 12 minutes.

```python  
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('LLM-Research/Meta-Llama-3.1-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```
> Note: remember to change `cache_dir` to your own model download path.

## Code Preparation

To build an `LLM` application easily, we define a custom `LLM` class based on the locally deployed `LLaMA3_1_LLM`. This connects `LLaMA3.1` to the `LangChain` framework. After the custom `LLM` class is done, you call the `LangChain` interfaces in exactly the same way. You do not need to worry about differences in the underlying model calls.

Defining a custom `LLM` class for the locally deployed `LLaMA3.1` is not complex. Inherit a subclass from the `LangChain.llms.base.LLM` class, then override the constructor and the `_call` function:

Create a file named `LLM.py` in the current path and put the content below in it. Save the file after pasting.

```python
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class LLaMA3_1_LLM(LLM):
    # Custom LLM class based on the local llama3.1
    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None
        
    def __init__(self, mode_name_or_path :str):

        super().__init__()
        print("Loading model from local...")
        self.tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        print("Local model loaded")

    
    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        input_ids = self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        model_inputs = self.tokenizer([input_ids], return_tensors="pt").to(self.model.device)        
        generated_ids = self.model.generate(model_inputs.input_ids,max_new_tokens=512)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
        
    @property
    def _llm_type(self) -> str:
        return "LLaMA3_1_LLM"
```

In the class definition above, we override the constructor and the `_call` function. In the constructor, we load the locally deployed `LLaMA3.1` model when the object is created. This avoids reloading the model on every call, which takes a long time. The `_call` function is the core function of the `LLM` class. `LangChain` calls this function to call the `LLM`. In this function, we call the `generate` method of the already created model. This calls the model and returns the result.

In the overall project, we package the code above as `LLM.py`. Later we import the custom LLM class directly from this file.

## Call

Then you can use it just like any other LangChain large model feature.

> Note: remember to change the model path to your own path.

```python
from LLM import LLaMA3_1_LLM
llm = LLaMA3_1_LLM(mode_name_or_path = "/root/autodl-tmp/LLM-Research/Meta-Llama-3___1-8B-Instruct")

print(llm("你好呀"))
```

![Terminal output showing the model reply](/images/llama3-1/02-1.webp)
