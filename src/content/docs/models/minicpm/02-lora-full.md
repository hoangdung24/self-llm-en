---
title: "MiniCPM-2B-chat LoRA and Full Fine-Tuning"
description: "Fine-tune MiniCPM-2B-chat with LoRA or full parameter training and run it with deepspeed."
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

> **Note: pick a machine whose `cpu` is `intel`. An `amd` `cpu` may cause `deepspeed zero2 offload` to fail to load.**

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

pip install peft deepspeed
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

## Dataset Construction

Fine-tuning of an LLM usually means the instruction fine-tuning process. Instruction fine-tuning means that the fine-tuning data we use has the form:

```json
{
    "instrution":"回答以下用户问题，仅输出答案。",
    "input":"1+1等于几?",
    "output":"2"
}
```

Here, `instruction` is the user instruction, which tells the model the task it must complete. `input` is the user input, the content needed to complete the user instruction. `output` is the output the model should give.

Our core training goal is to give the model the ability to understand and follow user instructions. Therefore, when you build the instruction set, you should build task instructions that target your goal task. For example, in this section we use the [Chat-甄嬛](https://github.com/KMnO4-zx/huanhuan-chat) project, open sourced by the author and collaborators, as an example. Our goal is to build a personalized LLM that can mimic the dialogue style of Zhen Huan. So the instructions we build have the form:

```json
{
    "instruction": "现在你要扮演皇帝身边的女人--甄嬛",
    "input":"你是谁？",
    "output":"家父是大理寺少卿甄远道。"
}
```

All the instruction data we built is under the `dataset` directory in the root.

## Data Formatting

The data for `Lora` training must be formatted and encoded before it is fed to the model for training. If you are familiar with the `Pytorch` model training flow, you know that we usually encode the input text as input_ids and the output text as `labels`, and the encoded results are multi-dimensional vectors. First we define a preprocessing function. This function encodes the input and output text of each sample and returns an encoded dictionary:

```python
def process_func(example):
    MAX_LENGTH = 512    # The Llama tokenizer splits one Chinese character into several tokens, so raise the max length a little to keep the data complete
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(f"<用户>{example['instruction']+example['input']}<AI>", add_special_tokens=False)  # add_special_tokens does not add special_tokens at the start
    response = tokenizer(f"{example['output']}", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # Because we also care about the eos token, pad with 1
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

The `Prompt_Template` that `MiniCPM` uses is the default `Prompt_Template` of `transformers`. If you are interested, you can check the source code in the `transformers` repo.


## Load the Model

The model loads in half precision. If your GPU is newer, you can load it in `torch.bfolat` form. For a custom model, you must set the `trust_remote_code` parameter to `True`.

```python
tokenizer = AutoTokenizer.from_pretrained('./OpenBMB/miniCPM-bf32', use_fast=False, trust_remote_code=True)
tokenizer.padding_side = 'right'
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained('./OpenBMB/miniCPM-bf32', trust_remote_code=True, torch_dtype=torch.half, device_map="auto")
```

## Define LoraConfig

The `LoraConfig` class can set many parameters, but there are not many main ones. Here is a simple explanation. If you are interested, you can read the source code directly.

- `task_type`: the model type
- `target_modules`: the names of the model layers to train. These are mainly the layers in the `attention` part. Different models have different layer names. You can pass an array, a string, or a regular expression.
- `r`: the rank of `lora`. See the `Lora` principle for details.
- `lora_alpha`: `Lora alaph`. See the `Lora` principle for its exact effect.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alaph. See the Lora principle for its exact effect.
    lora_dropout=0.1# Dropout ratio
)
```

> Note: for full fine-tuning, you can choose not to load `LoraConfig` when you load the model.

## Custom TrainingArguments Parameters

The source code of the `TrainingArguments` class also explains the exact effect of each parameter. You can explore them yourself. Here we explain a few common ones.

- `output_dir`: the model output path
- `per_device_train_batch_size`: the `batch_size`, as the name says
- `gradient_accumulation_steps`: gradient accumulation. If your GPU memory is small, set `batch_size` smaller and increase gradient accumulation.
- `logging_steps`: after how many steps to print a `log`
- `num_train_epochs`: the `epoch`, as the name says

There are many more parameters you can tune. If you are interested, look at the `transformers` source. You are also welcome to submit a PR to this project.


## Train with deepspeed

`deepspeed` is a distributed training tool. It makes distributed training easy. Here we train with `deepspeed`.

- For `lora` training, uncomment line 67 in `train.py`, then run the `train.sh` script.

> lora training needs about 14G of GPU memory. Because gradient checkpointing is off, memory usage is a little higher.

```python
# Create the model and load it in half precision
model = AutoModelForCausalLM.from_pretrained(finetune_args.model_path, trust_remote_code=True, torch_dtype=torch.half, device_map={"": int(os.environ.get("LOCAL_RANK") or 0)})

model = get_peft_model(model, config)
```

- For full training, just run the `train.sh` script.

> Full training needs about 22G of GPU memory. Because the deepspeed zero2 cpu offload feature is on, optimizer parameters load into the cpu for computation, so memory usage drops.
