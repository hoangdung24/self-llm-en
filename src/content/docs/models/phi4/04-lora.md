---
title: "Phi-4 LoRA Fine-Tuning"
description: "Fine-tune Phi-4 with LoRA using transformers and peft, from data formatting to training and inference."
---

This section briefly introduces how to fine-tune the Phi-4 model with LoRA based on frameworks such as transformers and peft. LoRA is an efficient fine-tuning method. For a deep look at its principles, see the blog post: [Zhihu | LoRA in simple terms](https://zhuanlan.zhihu.com/p/650197598).

This tutorial provides a [nodebook](04-Phi-4-Lora.ipynb) file in the same directory to help you learn better.

## Environment Setup

The base environment for this page is:

```
----------------
ubuntu 22.04
Python 3.12.3
cuda 12.1
pytorch 2.3.0
----------------
```
> This page assumes that you have already installed the PyTorch (cuda) environment above. Install it yourself if you have not.

First change the `pip` source to speed up the download, then install the dependency packages:

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.22.0  # For model download and management
pip install transformers==4.47.1  # Hugging Face model library, for loading and training models
pip install streamlit==1.41.1
pip install sentencepiece==0.2.0
pip install accelerate==0.34.2  # For distributed training and mixed precision training
pip install datasets==2.20.0  # For loading and processing datasets
pip install peft==0.11.1  # For LoRA fine-tuning
```

> Some learners may have trouble with the environment setup. We prepared a Phi-4 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly. ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-phi4***

In this tutorial we place the fine-tuning dataset in the root directory [/dataset](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json).

## Model Download

`modelscope` is a model management and download tool. It supports fast model downloads from platforms such as Hugging Face.

Here we use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name, the second argument `cache_dir` is the model download path, and the third argument `revision` is the model version number.

Create a file named `model_download.py` under the `/root/autodl-tmp` path and paste the code below into it. Save the file promptly. Run `python /root/autodl-tmp/model_download.py` in the terminal to start the download. The model size is 28GB, and the download takes about 20 minutes.

![Model download in progress](/images/phi4/image04-1.webp)

> Note: do not run this directly in a notebook.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('LLM-Research/phi-4', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change cache_dir to your own model download path.

## Instruction Set Construction

Fine-tuning of an LLM usually means the instruction fine-tuning process. Instruction fine-tuning means the fine-tuning data has the form:

```json
{
  "instruction": "回答以下用户问题，仅输出答案。",
  "input": "1+1等于几?",
  "output": "2"
}
```

Here `instruction` is the user instruction, which tells the model the task it must complete. `input` is the user input, the content needed to complete the user instruction. `output` is the output the model should give.

That is, our core training goal is to give the model the ability to understand and follow user instructions. So when we build the instruction set, we should build a task-specific instruction set for our target task. For example, in this section we use the [Chat-Zhenhuan](https://github.com/KMnO4-zx/huanhuan-chat) project, an open-source project co-authored by the writer, as an example. Our goal is to build a personalized LLM that can imitate the dialogue style of Zhenhuan, so the instructions we build have the form:

```json
{
  "instruction": "你是谁？",
  "input": "",
  "output": "家父是大理寺少卿甄远道。"
}
```

The full instruction dataset we built is in the root directory.

## Data Formatting

The data for `Lora` training must be formatted and encoded before it is fed to the model for training. If you are familiar with the `Pytorch` model training flow, you know that we usually encode the input text as `input_ids` and the output text as `labels`. Both results are multi-dimensional vectors. Here we first define a preprocessing function. This function encodes the input and output text of each sample and returns an encoded dictionary that the model can use:

```python
def process_func(example):
    MAX_LENGTH = 384    # The Llama tokenizer splits one Chinese character into multiple tokens, so the maximum length needs to be larger to keep the data complete
    input_ids, attention_mask, labels = [], [], []
    # Build the input of the instruction part
    instruction = tokenizer(
        f"<|im_start|>system\n现在你要扮演皇帝身边的女人--甄嬛<|im_end|>\n" 
        f"<|im_start|>user\n{example['instruction'] + example['input']}<|im_end|>\n"  
        f"<|im_start|>assistant\n",  
        add_special_tokens=False   
    )
    # Build the input of the model reply part
    response = tokenizer(
        f"{example['output']}",
        add_special_tokens=False 
    )
    # Concatenate the input_ids of the instruction part and the reply part
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    # Concatenate the attention_mask of the instruction part and the reply part
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # The EOS token must also be attended to, so we add 1
    # Build the labels
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]  # For the instruction part, use -100 to ignore its loss computation; for the reply part, keep its input_ids as the labels
    # Truncate if the total length exceeds the maximum length
    if len(input_ids) > MAX_LENGTH: 
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
```

The `Prompt Template` format used by `Phi-4` is:

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
你是谁？<|im_end|>
<|im_start|>assistant
我是一个有用的助手。<|im_end|>
```

## Load the tokenizer and the half-precision model

The `tokenizer` is the tool that converts text into numbers the model can understand. The `model` is the core part that generates text from those numbers.

The `model` is loaded in half precision. If your GPU is relatively new, you can load it in `torch.bfolat` form. For a custom model you must set `trust_remote_code=True`, so that loading the custom code does not raise an error.

```python
tokenizer = AutoTokenizer.from_pretrained('/root/autodl-tmp/LLM-Research/phi-4', use_fast=False, trust_remote_code=True)
tokenizer.pad_token_id = tokenizer.eos_token_id = 100265  # 100265 == '<|im_end|>'

model = AutoModelForCausalLM.from_pretrained('/root/autodl-tmp/LLM-Research/phi-4', device_map="auto",torch_dtype=torch.bfloat16)
```

> Note: remember to change this to your own model path.

## Define LoraConfig

You can set many parameters in the `LoraConfig` class, but there are not many main parameters. Here is a short explanation. If you are interested, read the source code directly.

- `task_type`: the model type
- `target_modules`: the names of the model layers to train, mainly the layers in the `attention` part. Different models have different layer names. You can pass an array, a string, or a regular expression.
- `r`: the rank of `lora`. See the `Lora` principles for details.
- `lora_alpha`: `Lora alaph`. See the `Lora` principles for its specific effect.
- `lora_dropout`: the `Dropout` ratio of the `Lora` layers, used to prevent overfitting. See the `Lora` principles for its specific effect.

What is the `Lora` scaling? It is of course not `r` (the rank). This scaling is `lora_alpha/r`. In this `LoraConfig` the scaling is 4 times.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alaph, see the Lora principles for its specific effect
    lora_dropout=0.1# Dropout ratio
)
```

## Custom TrainingArguments parameters

The source code of the `TrainingArguments` class also explains the specific effect of each parameter. You can explore it yourself. Here we only briefly cover a few common ones.

- `output_dir`: the model output path
- `per_device_train_batch_size`: as the name says, the `batch_size`, the batch size
- `gradient_accumulation_steps`: gradient accumulation. If your VRAM is small, you can set a smaller `batch_size` and increase the gradient accumulation.
- `logging_steps`: output a `log` every how many steps
- `num_train_epochs`: as the name says, the `epoch`, the training rounds
- `gradient_checkpointing`: gradient checkpointing. Once this is enabled, the model must run `model.enable_input_require_grads()`. You can explore the principle yourself. We do not cover it in detail here.

```python
args = TrainingArguments(
    output_dir="./output/phi4_lora",
    per_device_train_batch_size=1,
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

We use the `Trainer` class to manage the training process. `TrainingArguments` sets the training parameters, and `Trainer` handles the actual training logic.

```python
trainer = Trainer(
    model=model,  # The model to train
    args=args,  # Training parameters
    train_dataset=tokenized_id,  # Training dataset
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),  # Data collator
)
trainer.train()  # Start training
```
![Training progress](/images/phi4/image04-2.webp)

> Training takes about 30 minutes.

## Load the lora weights for inference

After training, you can load the `lora` weights for inference as follows:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = '/root/autodl-tmp/LLM-Research/phi-4'
lora_path = 'output/phi4_lora/checkpoint-300' # Change this to the checkpoint path of your lora output

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path, trust_remote_code=True)

# Load the model
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True).eval()

# Load the lora weights
model = PeftModel.from_pretrained(model, model_id=lora_path)

prompt = "你是谁？"
inputs = tokenizer.apply_chat_template([
    {"role": "system", "content": "现在你要扮演皇帝身边的女人--甄嬛"},
    {"role": "user", "content": prompt}
],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       ).to(model.device)  # Make sure to move inputs to the device of the model to keep the devices consistent


gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
    outputs = outputs[:, inputs['input_ids'].shape[1]:]
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```
![Inference result](/images/phi4/image04-3.webp)

> Note: change this to your own model path.

> If you see the error `Some parameters are on the meta device because they were offloaded to the cpu.`, shut down the instance, restart it, and run only this piece of code.
