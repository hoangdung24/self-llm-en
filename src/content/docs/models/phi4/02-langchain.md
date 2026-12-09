---
title: "Phi-4 LangChain Integration"
description: "Install the dependencies, download Phi-4, wrap the local model in a custom LangChain LLM class, and call it."
---

## Environment Setup

The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This page assumes that you have already installed the PyTorch (cuda) environment above. Install it yourself if you have not.

Change the pip source to speed up the download, then install the dependency packages.

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install transformers==4.44.2
pip install huggingface-hub==0.25.0
pip install accelerate==0.34.2
pip install modelscope==1.18.0
pip install langchain==0.3.0
```

> Some learners may have trouble with the environment setup. We prepared a Phi-4 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly. ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-phi4***

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name (how do you find this name? Search the model in the ModelScope community, as shown in the boxed area in the figure), the `cache_dir` argument is the model download path, and the `revision` argument defaults to `master`.

Create a file named `model_download.py` in `/root/autodl-tmp` and enter the content below. Save the file after you paste the code. Run `python model_download.py` to start the download. The model size is about 28 GB, and the download takes about 10 to 20 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('LLM-Research/phi-4', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your own model download path.

![Phi-4 model information page](/images/phi4/image02-1.webp)

## Code Preparation

To build `LLM` applications easily, we need a custom `LLM` class based on the locally deployed `Phi_4_LLM`. This class mainly loads and calls a local pre-trained language model such as Phi_4, and it generates a text response from a given prompt. In this way we connect `Phi_4` to the `LangChain` framework. After you finish the custom `LLM` class, you can call the `LangChain` interface in exactly the same way, and you do not need to worry about differences in the underlying model calls.

The custom `LLM` class based on the locally deployed `Phi_4` is not complex. We only need to inherit a subclass from the `LangChain.llms.base.LLM` class and override the constructor and the `_call` function:

Create a file named `LLM.py` in the current path and enter the content below. Save the file after you paste the code.

```python
from langchain.llms.base import LLM  # Base class, used to implement a custom language model
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun # Callback manager, used to handle events during model runs
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, LlamaTokenizerFast # Libraries provided by Hugging Face, used to load pre-trained NLP models
import torch

class Phi_4_LLM(LLM):
    # Custom LLM class based on the local Phi_4
    tokenizer: AutoTokenizer = None # tokenizer: converts input text into tokens the model can understand
    model: AutoModelForCausalLM = None    # model: the pre-trained language model    
    def __init__(self, mode_name_or_path :str): # The __init__ method initializes the model and the tokenizer

        super().__init__()
        print("Loading model from local path...")
        self.tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, use_fast=False) # Load the tokenizer with AutoTokenizer.from_pretrained
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id = 100265
        self.model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16, device_map="auto")  # Load the pre-trained causal language model with AutoModelForCausalLM.from_pretrained, set the data type to bfloat16, and use the automatic device allocation strategy.
        self.model.generation_config = GenerationConfig.from_pretrained(mode_name_or_path) # Set the generation configuration
        print("Finished loading the local model")
        
    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any): # The _call method generates the text response

        messages = [{"role": "user", "content": prompt }] # Build the message list, which contains the user role and the prompt content
        input_ids = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) # Apply the chat template with apply_chat_template and get the input IDs
        model_inputs = self.tokenizer([input_ids], return_tensors="pt").to(self.model.device) # Convert the input IDs to PyTorch tensors and move them to the GPU
        generated_ids = self.model.generate(model_inputs.input_ids, attention_mask=model_inputs['attention_mask'], max_new_tokens=512) # Generate new tokens with the generate method
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ] # Process the generated tokens, remove the input part, and keep only the newly generated part
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]       
        return response # Decode the generated tokens into a text response and return it
    @property
    def _llm_type(self) -> str:
        return "Phi_4"
```

In the class definition above we override the constructor and the `_call` function. In the constructor we load the locally deployed `Phi_4` model as soon as the object is instantiated. This avoids the long time needed to reload the model on every call. The `_call` function is the core function of the `LLM` class. `LangChain` calls this function to call the `LLM`. In this function we call the `generate` method of the already instantiated model, so we call the model and return the result.

In the overall project we package the code above as `LLM.py`, and later we import the custom LLM class directly from that file.

## Call

Then you can use it just like any other LangChain large model feature.

> Note: remember to change the model path to your own path.

```python
from LLM import Phi_4_LLM
llm = Phi_4_LLM(mode_name_or_path = "/root/autodl-tmp/LLM-Research/phi-4")

print(llm("你是谁"))
```

![Phi-4 call result](/images/phi4/image02-2.webp)

## Error

When I called the model I got an error, as shown in the figure below:

![Phi-4 error message](/images/phi4/image02-3.webp)

The cause of the error is that I first wrote the class name as Phi_4 in the LLM.py file. The line `from LLM import Phi_4_LLM` imports the `Phi_4_LLM` class from the `LLM` module. You only need to keep the two names the same. So after I changed Phi_4 to Phi_4_LLM, the call succeeded.

![Phi-4 successful call after the fix](/images/phi4/image02-4.webp)
