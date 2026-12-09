---
title: "GLM-4-9B-chat LangChain Integration"
description: "Write a custom LLM class that wraps GLM-4-9B-chat and call it through the LangChain framework."
---

## Environment Setup

On top of the `Environment Setup` and `Model Download` of `01-ChatGLM4-9B-chat FastApi Deployment and Serving`, you also need to install the `langchain` package. If you do not need the FastAPI features, you can skip `fastapi、uvicorn、requests`.

```bash
pip install langchain==0.2.1
```
Note that langchain uses the v0.2 version released in May 2024 here. The code in this tutorial was also tested against langchain 0.1.15, downloaded as follows:
```bash
pip install langchain==0.1.15
```

> Some users may hit problems while configuring the environment. We prepared a GLM-4 environment image on the AutoDL platform. This image fits the GLM-4 deployment environment that this tutorial needs. Click the link below to create an AutoDL example directly. vLLM requires a high torch version. A higher version supports more models and gives better results, so we build a fresh image. **https://www.codewithgpu.com/i/datawhalechina/self-llm/GLM-4**

## Code Preparation

To build LLM apps easily, we need a custom LLM class based on the locally deployed Chat. This class connects ChatGLM4 to the LangChain framework. After you finish the custom LLM class, you can call the LangChain interface in exactly the same way. You do not need to care about differences in the underlying model calls.

The custom LLM class based on the locally deployed ChatGLM4 is not complex. We only need to inherit a subclass from the Langchain.llms.base.LLM class and override the constructor and the _call function:

```python
from langchain.llms.base import LLM
from typing import Any, List, Optional, Dict
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class ChatGLM4_LLM(LLM):
    # Custom LLM class based on local ChatGLM4
    tokenizer: AutoTokenizer = None
    model: AutoModelForCausalLM = None
    gen_kwargs: dict = None
        
    def __init__(self, mode_name_or_path: str, gen_kwargs: dict = None):
        super().__init__()
        print("Loading model from local...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            mode_name_or_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            mode_name_or_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto"
        ).eval()
        print("Finished loading the local model")
        
        if gen_kwargs is None:
            gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
        self.gen_kwargs = gen_kwargs
        
    def _call(self, prompt: str, stop: Optional[List[str]] = None,
              run_manager: Optional[CallbackManagerForLLMRun] = None,
              **kwargs: Any) -> str:
        messages = [{"role": "user", "content": prompt}]
        model_inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_tensors="pt", return_dict=True, add_generation_prompt=True
        )
        generated_ids = self.model.generate(**model_inputs, **self.gen_kwargs)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs['input_ids'], generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
    
    @property
    def _identifying_params(self) -> Dict[str, Any]:
        """Return the dictionary used to identify the LLM. This is critical for caching and tracking."""
        return {
            "model_name": "glm-4-9b-chat",
            "max_length": self.gen_kwargs.get("max_length"),
            "do_sample": self.gen_kwargs.get("do_sample"),
            "top_k": self.gen_kwargs.get("top_k"),
        }

    @property
    def _llm_type(self) -> str:
        return "glm-4-9b-chat"
```
In the class definition above, we override the constructor and the _call function. For the constructor, we load the locally deployed ChatGLM4 model at the start of object creation. This avoids the wasted time of reloading the model on every call. The _call function is the core function of the LLM class. LangChain calls this function to call the LLM. In this function, we call the generate method of the already created model to run the model and return the result.

Also, when you write a custom LLM class, you must define the _identifying_params property as the langchain framework requires. This property returns a dictionary that holds the parameters that uniquely identify this LLM instance. This feature is very important for caching and tracking, because it helps the system identify different model configs and do effective cache management and log tracking.

In the whole project, we wrap this code into LLM.py, and later import the custom ChatGLM4_LLM class directly from that file.

## Calling

Then you can use it like any other langchain large model feature.

```python
from LLM import ChatGLM4_LLM
gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
llm = ChatGLM4_LLM(mode_name_or_path="/root/autodl-tmp/ZhipuAI/glm-4-9b-chat", gen_kwargs=gen_kwargs)
print(llm.invoke("你是谁"))
```

![The model returns a reply](/images/glm-4/image02-1.webp)
