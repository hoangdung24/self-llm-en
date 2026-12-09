---
title: "GLM-4-9B-chat LoRA Fine-Tuning"
description: "Fine-tune GLM-4-9B-chat with LoRA using transformers and peft, then run inference with the saved weights."
---

# GLM4-9B-chat Lora Fine-Tuning.

This section briefly explains how to do Lora fine-tuning on the LLaMA3-8B-Instruct model with transformers, peft, and other frameworks. Lora is an efficient fine-tuning method. To understand its principle in depth, see this blog: [Zhihu | Lora Explained Simply](https://zhuanlan.zhihu.com/p/650197598).

This tutorial provides a [notebook](https://github.com/datawhalechina/self-llm/blob/master/models/GLM-4/05-GLM-4-9B-chat%2520Lora%2520%E5%BE%AE%E8%B0%83.ipynb) file in the same directory to help you learn better.

## Environment Setup

On the Autodl platform, rent a machine with a 3090 or similar GPU that has 24 GB of video memory. Select the image `PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1` as shown below.
Next, open the JupyterLab of the server you just rented. Open a terminal inside it to configure the environment, download the model, and run the demo.

![Screenshot of the machine configuration options](/images/glm-4/image-1.webp)

## Environment Configuration

After the basic environment setup and local model deployment, you also need to install some third-party libraries. Use the commands below:

```bash
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.9.5
pip install "transformers>=4.40.0"
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.29.3
pip install datasets==2.19.0
pip install peft==0.10.0
pip install tiktoken==0.7.0

MAX_JOBS=8 pip install flash-attn --no-build-isolation
```

> Note: flash-attn installs slowly, it takes about ten minutes or more.

> Some users may hit problems while configuring the environment. We prepared a GLM-4 environment image on the AutoDL platform. This image fits the GLM-4 deployment environment that this tutorial needs. Click the link below to create an AutoDL example directly. vLLM requires a high torch version. A higher version supports more models and gives better results, so we build a fresh image. **https://www.codewithgpu.com/i/datawhalechina/self-llm/GLM-4**

In this section we put the fine-tuning dataset at the root [/dataset](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json).

## Model Download

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path for the model.

Create a model_download.py file under /root/autodl-tmp and put the content below in it. Save the file after you paste the code, as shown below. Then run `python /root/autodl-tmp/model_download.py` to start the download.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('ZhipuAI/glm-4-9b-chat', cache_dir='/root/autodl-tmp/glm-4-9b-chat', revision='master')
```

## Instruction Set Construction

LLM fine-tuning usually means the instruction fine-tuning process. The fine-tuning data we use looks like this:

```json
{
  "instruction": "回答以下用户问题，仅输出答案。",
  "input": "1+1等于几?",
  "output": "2"
}
```

Here, `instruction` is the user instruction. It tells the model the task it must complete. `input` is the user input, the content required to complete the user instruction. `output` is the output the model should give.

Our core training goal is to give the model the ability to understand and follow user instructions. So when you build the instruction set, build a task instruction set specific to your target task. For example, in this section we use the open source [Chat-甄嬛](https://github.com/KMnO4-zx/huanhuan-chat) project by the author as an example. Our goal is to build a personalized LLM that can imitate the conversation style of Zhen Huan. So the instruction we build looks like this:

```json
{
  "instruction": "你是谁？",
  "input": "",
  "output": "家父是大理寺少卿甄远道。"
}
```

All the instruction data we built is in the root directory.

## Data Formatting

The data for `Lora` training must be formatted and encoded before it is fed to the model. If you know the `Pytorch` model training flow, you know we usually encode the input text as input_ids and the output text as `labels`. The encoded results are all multi-dimensional vectors. We first define a preprocessing function. This function encodes the input and output text of each sample and returns an encoded dictionary:

```python
def process_func(example):
    MAX_LENGTH = 384
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer((f"[gMASK]<sop><|system|>\n假设你是皇帝身边的女人--甄嬛。<|user|>\n"
                            f"{example['instruction']+example['input']}<|assistant|>\n"
                            ), 
                            add_special_tokens=False)
    response = tokenizer(f"{example['output']}", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # We also attend to the eos token, so pad with 1
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]  
    if len(input_ids) > MAX_LENGTH:  # Truncate
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
```

The `Prompt Template` format used by `GLM4-9B-chat` is as follows:

```text
[gMASK]<sop><|system|> 
假设你是皇帝身边的女人--甄嬛。<|user|> 
小姐，别的秀女都在求中选，唯有咱们小姐想被撂牌子，菩萨一定记得真真儿的——<|assistant|> 
嘘——都说许愿说破是不灵的。<|endoftext|>
```

## Load the tokenizer and the half-precision model

The model is loaded in half precision. If your GPU is fairly new, you can load it with `torch.bfolat`. For a custom model, always set the `trust_remote_code` parameter to `True`.

```python
tokenizer = AutoTokenizer.from_pretrained('/root/autodl-tmp/glm-4-9b-chat/ZhipuAI/glm-4-9b-chat', use_fast=False, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained('/root/autodl-tmp/glm-4-9b-chat/ZhipuAI/glm-4-9b-chat', device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True)
```

## Define LoraConfig

The `LoraConfig` class takes many parameters, but there are not many main ones. A short overview follows. If you are interested, read the source code directly.

- `task_type`: model type
- `target_modules`: the names of the model layers to train. They are mainly the layers of the `attention` part. The layer names differ between models. You can pass an array, a string, or a regular expression.
- `r`: the rank of `lora`. For details see the `Lora` principle
- `lora_alpha`: `Lora alaph`. For details see the `Lora` principle

What is the `Lora` scaling? It is not `r` (the rank). This scaling is `lora_alpha/r`. In this `LoraConfig` the scaling is 4x.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],  # There is a known issue, only fine-tuning part is enough for the demo
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alaph, see the Lora principle for details
    lora_dropout=0.1# Dropout ratio
)
```

## Customize the TrainingArguments parameters

The source code of the `TrainingArguments` class also explains the role of each parameter. You can explore it yourself. Here we only cover a few common ones.

- `output_dir`: the model output path
- `per_device_train_batch_size`: as the name says, `batch_size`
- `gradient_accumulation_steps`: gradient accumulation. If your video memory is small, set `batch_size` smaller and increase the gradient accumulation.
- `logging_steps`: how many steps before one `log` output
- `num_train_epochs`: as the name says, `epoch`
- `gradient_checkpointing`: gradient checkpointing. Once enabled, the model must run `model.enable_input_require_grads()`. You can explore the principle yourself, we do not cover it here.

```python
args = TrainingArguments(
    output_dir="./output/GLM4",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    logging_steps=50,
    num_train_epochs=2,
    save_steps=100,
    learning_rate=1e-5,
    save_on_each_node=True,
    gradient_checkpointing=True
)
```

## Train with Trainer

```python
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_id,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)
trainer.train()

```

## Save the lora weights

```python
lora_path='./GLM4'
trainer.model.save_pretrained(lora_path)
tokenizer.save_pretrained(lora_path)
```

## Load the lora weights for inference

After training, you can load the `lora` weights for inference as follows:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = '/root/autodl-tmp/glm-4-9b-chat/ZhipuAI/glm-4-9b-chat'
lora_path = './GLM4_lora'

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)

# Load the model
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

# Load the lora weights
model = PeftModel.from_pretrained(model, model_id=lora_path)

prompt = "你是谁？"
inputs = tokenizer.apply_chat_template([{"role": "system", "content": "假设你是皇帝身边的女人--甄嬛。"},{"role": "user", "content": prompt}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       ).to('cuda')


gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
    outputs = outputs[:, inputs['input_ids'].shape[1]:]
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
