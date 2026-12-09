---
title: "LLaMA3 8B Instruct LangChain Integration"
description: "Wrap a local LLaMA3-8B-Instruct model in a custom LangChain LLM class and call it."
---

## Environment preparation

Rent a GPU machine with 24G of VRAM, such as a 3090, on the Autodl platform. Select the image `PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1 ` as shown below.

Next, open the JupyterLab of the server you just rented, and open a terminal in it to start environment setup, model download, and the run demo.

![Screenshot of the machine configuration options](/images/llama3/image-1.webp)

Switch the pip source to speed up the download and install the dependency packages.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.11.0
pip install langchain==0.1.15
pip install "transformers>=4.40.0" accelerate tiktoken einops scipy transformers_stream_generator==0.1.16
pip install -U huggingface_hub
```

> Some students may hit problems while configuring the environment. For that reason we prepared a LLaMA3 environment image on the AutoDL platform. This image works for all deployment environments in this repository. Click the link below and create an Autodl example directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-LLaMA3***

## Model download

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name, and the parameter cache_dir is the model download path.

Create a new file named model_download.py under the path /root/autodl-tmp and enter the following content in it. Remember to save the file after you paste the code, as shown below. Run `python /root/autodl-tmp/model_download.py` to start the download. The model size is 15 GB, and the download takes about 2 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('LLM-Research/Meta-Llama-3-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

## Code preparation

To build LLM applications easily, we need to define a custom LLM class based on the locally deployed LLaMA3_LLM, and connect LLaMA3 to the LangChain framework. After this custom LLM class is done, you can call the LangChain interface in a fully consistent way, without worrying about the differences in the underlying model calls.

Defining a custom LLM class based on the locally deployed LLaMA3 is not complex. We only need to inherit a subclass from the LangChain.llms.base.LLM class, and override the constructor and the _call function:

```python
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class LLaMA3_LLM(LLM):
    # Custom LLM class based on local llama3
    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None
        
    def __init__(self, mode_name_or_path :str):

        super().__init__()
        print("正在从本地加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        print("完成本地模型的加载")

    def bulid_input(self, prompt, history=[]):
        user_format='<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>'
        assistant_format='<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>'
        history.append({'role':'user','content':prompt})
        prompt_str = ''
        # Concatenate the history conversation
        for item in history:
            if item['role']=='user':
                prompt_str+=user_format.format(content=item['content'])
            else:
                prompt_str+=assistant_format.format(content=item['content'])
        return prompt_str
    
    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any):

        input_str = self.bulid_input(prompt=prompt)
        input_ids = self.tokenizer.encode(input_str, add_special_tokens=False, return_tensors='pt').to(self.model.device)
        outputs = self.model.generate(
            input_ids=input_ids, max_new_tokens=512, do_sample=True,
            top_p=0.9, temperature=0.5, repetition_penalty=1.1, eos_token_id=self.tokenizer.encode('<|eot_id|>')[0]
            )
        outputs = outputs.tolist()[0][len(input_ids[0]):]
        response = self.tokenizer.decode(outputs).strip().replace('<|eot_id|>', "").replace('<|start_header_id|>assistant<|end_header_id|>\n\n', '').strip()
        return response
        
    @property
    def _llm_type(self) -> str:
        return "LLaMA3_LLM"
```

In the class definition above, we override the constructor and the _call function. In the constructor, we load the locally deployed LLaMA3 model at the start of object instantiation. This avoids the long time cost of reloading the model on every call. The _call function is the core function of the LLM class. LangChain calls this function to call the LLM. In this function, we call the generate method of the instantiated model, so we can call the model and return the call result.

In the whole project, we package the code above as LLM.py, and later import the custom LLM class directly from that file.

```python
from LLM import LLaMA3_LLM
llm = LLaMA3_LLM(mode_name_or_path = "/root/autodl-tmp/LLM-Research/Meta-Llama-3-8B-Instruct")
llm("你是谁")
```

![Screenshot of the custom LLM class responding to a prompt](/images/llama3/image-2.webp)
