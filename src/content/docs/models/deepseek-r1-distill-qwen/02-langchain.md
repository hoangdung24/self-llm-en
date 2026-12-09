---
title: "DeepSeek-R1-Distill-Qwen-7B LangChain Integration"
description: "Wrap a local DeepSeek-R1-Distill-Qwen-7B model in a custom LLM class and call it through LangChain."
---

## Environment preparation

The base environment for this article is as follows:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This article assumes that you have already installed the Pytorch (cuda) environment above. If not, install it yourself.

Switch the pip source to speed up downloads and install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Switch the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install transformers==4.48.2
pip install huggingface-hub==0.28.1
pip install accelerate==1.3.0
pip install modelscope==1.22.3
pip install langchain==0.3.17
```

> Some learners may hit problems when they set up the environment. On the AutoDL platform we prepared an environment image for DeepSeek-R1-Distill-Qwen. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/DeepSeek-R1-Distill-Qwen***

## Download the model

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the download path for the model.

Create a `model_download.py` file and put the content below in it. Save the file after you paste the code, as shown below. Then run `python model_download.py` to start the download.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your model download path.

## Prepare the code

To build an `LLM` app easily, we need a custom `LLM` class based on the locally deployed `DeepSeek_R1_Distill_Qwen_LLM`. It connects `DeepSeek R1 Distill` to the `LangChain` framework. After you finish the custom `LLM` class, you can call the `LangChain` interface in the same way as any other model, and you do not need to handle differences in the underlying model calls.

The custom `LLM` class based on the locally deployed `DeepSeek R1 Distill` is not complex. We only need to inherit a subclass from the `LangChain.llms.base.LLM` class and rewrite the constructor and the `_call` function:

Create an `LLM.py` file in the current path and put the content below in it. Save the file after you paste the code.

```python
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch

class DeepSeek_R1_Distill_Qwen_LLM(LLM):
    # Custom LLM class based on the local DeepSeek_R1_Distill_Qwen
    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None
      
    def __init__(self, mode_name_or_path :str):

        super().__init__()
        print("Loading the model from local...")
        self.tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, use_fast=False)
        self.model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16, device_map="auto")
        self.model.generation_config = GenerationConfig.from_pretrained(mode_name_or_path)
        print("Finished loading the local model")
      
    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any):

        messages = [{"role": "user", "content": prompt }]
        input_ids = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([input_ids], return_tensors="pt").to('cuda')
        generated_ids = self.model.generate(model_inputs.input_ids, attention_mask=model_inputs['attention_mask'], max_new_tokens=8192) # Thinking needs more output tokens, set to 8K
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
      
        return response
    @property
    def _llm_type(self) -> str:
        return "DeepSeek_R1_Distill_Qwen_LLM"
```

In the class definition above, we rewrote the constructor and the `_call` function. For the constructor, we load the locally deployed `DeepSeek R1 Distill` model at the start of object instantiation. This avoids the long time that reloading the model on every call would take. The `_call` function is the core function of the `LLM` class. `LangChain` calls this function to call the `LLM`. In this function, we call the `generate` method of the already instantiated model, so we call the model and return the result.

In the overall project, we wrap the code above in `LLM.py`. Later we import the custom LLM class directly from that file.

## Call

Then you can use it just like any other langchain large model feature.

> Note: remember to change the model path to your path.

```python
from LLM import DeepSeek_R1_Distill_Qwen_LLM
import re

# Text split function
def split_text(text):
    pattern = re.compile(r' thinking(.*?)</think>(.*)', re.DOTALL) # Define the regex pattern
    match = pattern.search(text) # Match  thinkingthinking process</think>answer
  
    if match: # If the thinking process matched
        think_content = match.group(1).strip() # Get the thinking process
        answer_content = match.group(2).strip() # Get the answer
    else:
        think_content = "" # If no thinking process matched, set an empty string
        answer_content = text.strip() # Return the answer directly
  
    return think_content, answer_content
  
llm = DeepSeek_R1_Distill_Qwen_LLM(mode_name_or_path = "/root/autodl-tmp/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")

response = llm("我如何为我学习Python制定目标？")
think, answer = split_text(response) # Call split_text to split the thinking process and the answer
print(f"{"-"*20}思考{"-"*20}")
print(think) # Print the thinking
print(f"{"-"*20}回答{"-"*20}")
print(answer) # Print the answer
```

![Example chat with the model](/images/deepseek-r1-distill-qwen/02-1.webp)
