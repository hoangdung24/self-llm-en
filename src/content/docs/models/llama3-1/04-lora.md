---
title: "Llama 3.1 8B Instruct LoRA Fine-Tuning"
description: "Fine-tune Llama 3.1 8B Instruct with LoRA using transformers and peft, then run inference."
---

This section briefly explains how to fine-tune the LLaMA3_1-8B-Instruct model with Lora based on frameworks such as transformers and peft. Lora is an efficient fine-tuning method. For a deeper look at the principle, see this blog: [Zhihu | Explaining Lora in Simple Terms](https://zhuanlan.zhihu.com/p/650197598).


This tutorial provides a [notebook](https://github.com/datawhalechina/self-llm/blob/master/models/Llama3_1/04-LLaMA3_1-8B-Instruct%2520Lora.ipynb) file in the same directory to help you learn better.

## Environment Setup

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

First change the `pip` source to speed up downloads, then install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.16.1
pip install transformers==4.43.2
pip install accelerate==0.32.1
pip install peft==0.11.1
pip install datasets==2.20.0
```

> Some learners may hit problems when configuring the environment. We prepared a LLaMA3-1 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-llama3.1***

In this tutorial, we place the fine-tuning dataset under the root directory [/dataset](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json).

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name. The cache_dir argument is the model download path.

Create a file named `model_download.py` in the current path and put the content below in it. Save the file after pasting, as shown in the image. Run `python model_download.py` to start the download. The model size is 15GB. The download takes about 5 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('LLM-Research/Meta-Llama-3.1-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your own model download path.

## Instruction Set Construction

Fine-tuning of an LLM usually means the instruction fine-tuning process. Instruction fine-tuning means that the fine-tuning data has this shape:

```json
{
    "instruction":"回答以下用户问题，仅输出答案。",
    "input":"1+1等于几?",
    "output":"2"
}
```

Here, `instruction` is the user instruction. It tells the model which task it must complete. `input` is the user input. It is the input content needed to complete the user instruction. `output` is the output the model should give.

Our core training goal is to give the model the ability to understand and follow user instructions. So when we build the instruction set, we should build a task instruction set for our target task. For example, in this section we use the [Chat-甄嬛](https://github.com/KMnO4-zx/huanhuan-chat) project, which the author co-open-sourced, as an example. Our goal is to build a personalized LLM that can simulate the dialogue style of Zhen Huan. So the instruction we build has this shape:

```json
{
    "instruction": "你是谁？",
    "input":"",
    "output":"家父是大理寺少卿甄远道。"
}
```

All the instruction data we built is under the root directory.


## Data Formatting

The `Lora` training data must be formatted and encoded before it is fed to the model for training. If you are familiar with the `Pytorch` model training process, you know that we usually encode the input text as input_ids and the output text as `labels`. The encoded results are all multi-dimensional vectors. We first define a preprocessing function. This function encodes the input and output text for each sample and returns an encoded dictionary:

```python
def process_func(example):
    MAX_LENGTH = 384    # The Llama tokenizer splits one Chinese character into multiple tokens, so we raise the max length to keep the data complete
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n现在你要扮演皇帝身边的女人--甄嬛<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{example['instruction'] + example['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)  # add_special_tokens does not add special_tokens at the start
    response = tokenizer(f"{example['output']}<|eot_id|>", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # We also attend to the eos token, so fill it with 1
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

The `Prompt Template` format used by `LLaMA3.1` looks like this:

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

现在你要扮演皇帝身边的女人--甄嬛<|eot_id|><|start_header_id|>user<|end_header_id|>

你好呀<|eot_id|><|start_header_id|>assistant<|end_header_id|>

你好，我是甄嬛，你有什么事情要问我吗？<|eot_id|><|start_header_id|>assistant<|end_header_id|>
```

## Load the Tokenizer and Half-Precision Model

Load the model in half-precision form. If your GPU is newer, you can load it with `torch.bfolat`. For a custom model you must set the `trust_remote_code` argument to `True`.

```python
tokenizer = AutoTokenizer.from_pretrained('/root/autodl-tmp/LLM-Research/Meta-Llama-3.1-8B-Instruct', use_fast=False, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained('/root/autodl-tmp/LLM-Research/Meta-Llama-3.1-8B-Instruct', device_map="auto",torch_dtype=torch.bfloat16)
```

> Note: remember to change this to your own model path.

## Define LoraConfig

The `LoraConfig` class can set many parameters, but there are not many main parameters. Here is a short explanation. If you are interested, read the source code.

- `task_type`: the model type
- `target_modules`: the names of the model layers to train. These are mainly the layers in the `attention` part. Different models have different layer names. You can pass an array, a string, or a regular expression.
- `r`: the rank of `lora`. For details, see the `Lora` principle
- `lora_alpha`: `Lora alaph`. For details, see the `Lora` principle

What is the `Lora` scaling? It is not `r` (the rank). The scaling is `lora_alpha/r`. In this `LoraConfig` the scaling is 4 times.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alaph. For details, see the Lora principle
    lora_dropout=0.1# Dropout ratio
)
```

## Custom TrainingArguments Parameters

The source code of the `TrainingArguments` class also explains what each parameter does. You can explore them yourself. Here is a short list of a few common ones.

- `output_dir`: the model output path
- `per_device_train_batch_size`: as the name says, the `batch_size`
- `gradient_accumulation_steps`: gradient accumulation. If your video memory is small, set `batch_size` smaller and raise the gradient accumulation.
- `logging_steps`: after how many steps to print a `log`
- `num_train_epochs`: as the name says, the `epoch`
- `gradient_checkpointing`: gradient checkpointing. Once you turn this on, the model must run `model.enable_input_require_grads()`. You can explore the principle yourself. We do not explain it in detail here.

```python
args = TrainingArguments(
    output_dir="./output/llama3_1_instruct_lora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    logging_steps=10,
    num_train_epochs=3,
    save_steps=100, 
    learning_rate=1e-4,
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

## Load the LoRA Weights for Inference

After training, you can load the `lora` weights for inference as shown below:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = '/root/autodl-tmp/LLM-Research/Meta-Llama-3.1-8B-Instruct'
lora_path = '/root/autodl-tmp/output/llama3_1_instruct_lora/checkpoint-100' # Change this to the checkpoint path that matches your lora output

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)

# Load the model
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

# Load the lora weights
model = PeftModel.from_pretrained(model, model_id=lora_path)

prompt = "你是谁？"

messages = [
        {"role": "system", "content": "假设你是皇帝身边的女人--甄嬛。"},
        {"role": "user", "content": prompt}
]

input_ids = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=512)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
```
