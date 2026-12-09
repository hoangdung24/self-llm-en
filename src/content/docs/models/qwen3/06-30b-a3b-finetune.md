---
title: "Qwen3-30B-A3B Fine-Tuning with SwanLab"
description: "Fine-tune Qwen3-30B-A3B with LoRA on the Huanhuan dataset and track the run with SwanLab."
---

This section gives a short guide on how to fine-tune the Qwen3-30B-A3B model with LoRA, based on frameworks such as transformers and peft. We use the **Huanhuan dataset** from the [Chat-甄嬛](https://github.com/KMnO4-zx/huanhuan-chat) project as the fine-tuning dataset. The goal is to build a personalized LLM that can mimic the dialogue style of Zhen Huan. The dataset path is [`../../dataset/huanhuan.json`](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json). We also use [SwanLab](https://github.com/swanhubx/swanlab) to monitor the training process and evaluate the model.

![Qwen3-30B-A3B LoRA fine-tuning first-page illustration](/images/qwen3/06-01.webp)

> **LoRA** is an efficient fine-tuning method. For a deep look at the principle, see this blog: [Zhihu | LoRA in simple terms](https://zhuanlan.zhihu.com/p/650197598).

> This tutorial also gives you a [**notebook file** Qwen3-30B-A3B 微调及 SwanLab 可视化记录.ipynb](https://github.com/datawhalechina/self-llm/blob/master/models/Qwen3/06-Qwen3-30B-A3B%2520%E5%BE%AE%E8%B0%83%E5%8F%8A%2520SwanLab%2520%E5%8F%AF%E8%A7%86%E5%8C%96%E8%AE%B0%E5%BD%95.ipynb) in the same directory, to help you learn.

- Code: the full fine-tuning code in the text, or the [06-Qwen3-30B-A3B 微调及 SwanLab 可视化记录.ipynb](https://github.com/datawhalechina/self-llm/blob/master/models/Qwen3/06-Qwen3-30B-A3B%2520%E5%BE%AE%E8%B0%83%E5%8F%8A%2520SwanLab%2520%E5%8F%AF%E8%A7%86%E5%8C%96%E8%AE%B0%E5%BD%95.ipynb) in this directory
- Visual training process: [KMnO4-zx/Qwen3-8B/Qwen3-30B-A3B-LoRA](https://swanlab.cn/@kmno4/Qwen3-8B/runs/q0bfaarpeohafvgpjpg9q/chart)
- Model: [Qwen3-30B-A3B](https://modelscope.cn/models/Qwen/Qwen3-30B-A3B)
- Dataset: [huanhuan](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json)
- VRAM need: about 85GB. If VRAM is not enough, lower per_device_train_batch_size. (The model itself takes about 60GB, so the VRAM need is high. The author trained on one H20.)

<br>

## Table of Contents

- [06-Qwen3-30B-A3B 微调及 SwanLab 可视化记录](#06-qwen3-30b-a3b-微调及-swanlab-可视化记录)
  - [目录](#目录)
  - [1. 环境配置](#1-环境配置)
  - [2. 模型下载](#2-模型下载)
  - [3. 指令集构建](#3-指令集构建)
  - [4. 数据格式化](#4-数据格式化)
  - [5. 加载 tokenizer 和半精度模型 (model)](#5-加载-tokenizer-和半精度模型-model)
  - [6. 定义 LoraConfig](#6-定义-loraconfig)
  - [7. 自定义 TrainingArguments 参数](#7-自定义-trainingarguments-参数)
  - [8. SwanLab 可视化](#8-swanlab-可视化)
    - [SwanLab 简介](#swanlab-简介)
    - [实例化 SwanLabCallback](#实例化-swanlabcallback)
  - [9. 使用 Trainer 训练](#9-使用-trainer-训练)
  - [10. 训练结果演示](#10-训练结果演示)
  - [11. 加载 LoRA 权重推理](#11-加载-lora-权重推理)

<br>

## 1. Environment Setup

The base development environment for the experiment is:

```
----------------
ubuntu 22.04
Python 3.12.3
cuda 12.4
pytorch 2.5.1
----------------
```

> This page assumes that you already installed the Pytorch(cuda) environment above. If not, install it first.

First, change the `pip` source to speed up downloads, then install the dependency packages:

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.25.0 # For model download and management
pip install transformers==4.51.3 # The Hugging Face model library, for model load and training
pip install accelerate==1.6.0 # For distributed training and mixed precision training
pip install datasets==3.5.1 # For dataset load and processing
pip install peft==0.15.2 # For LoRA fine-tuning
pip install swanlab==0.5.7 # For training monitoring and model evaluation
```

> Some users may hit problems when they set up the environment. We prepared a Qwen3 image on the AutoDL platform. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/Qwen3***

## 2. Model Download

`modelscope` is a model management and download tool. It supports fast model download from platforms such as ModelScope.

Here we use the `snapshot_download` function in `modelscope` to download the model. The first parameter `model_name_or_path` is the model name or a local path. The second parameter `cache_dir` is the model download path. The third parameter `revision` is the model version.

Create a `model_download.py` file under the `/root/autodl-tmp` path and paste the code below into it. Save the file.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('/data/Qwen/Qwen3-30B-A3B', cache_dir='./', revision='master')
```

> Note: change cache_dir to your own model download path.

Run `python /root/autodl-tmp/model_download.py` in the terminal to start the download. The model size is about 57GB, so the download takes a long time.

## 3. Instruction Set Construction

Fine-tuning of an LLM usually means instruction fine-tuning. Instruction fine-tuning uses fine-tuning data shaped like this:

```json
{
  "instruction": "回答以下用户问题，仅输出答案。",
  "input": "1+1等于几?",
  "output": "2"
}
```

Here, `instruction` is the user instruction, and it tells the model the task to do. `input` is the user input, and it is the input content needed to do the user instruction. `output` is the output the model should give.

So the core training goal is to give the model the ability to understand and follow user instructions. So when you build the instruction set, build the task instruction set for your target task.

For example, in this section we use the open-source [**Chat-甄嬛**](https://github.com/KMnO4-zx/huanhuan-chat) project as the example. Our goal is to build a personalized LLM that can mimic the dialogue style of Zhen Huan. So we build instructions shaped like this:

```json
{
  "instruction": "你是谁？",
  "input": "",
  "output": "家父是大理寺少卿甄远道。"
}
```

All the instruction data we build is saved in the root directory.

## 4. Data Formatting

The data for `LoRA` training must be formatted and encoded before it goes into the model. If you know the `Pytorch` model training flow, you know that we usually encode the input text as `input_ids` and the output text as `labels`. The encoded results are multi-dimensional vectors.

To get the Prompt Template of Qwen3-30B-A3B, build messages with the tokenizer and print them. Then check the output format of chat_template.

Because `Qwen3` is a hybrid reasoning model, you can choose to enable thinking mode by hand.

Thinking mode off:

```python
messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": '你好呀'},
            {"role": "assistant", "content": '有什么可以帮你的？'}
            ]
# Format the messages with chat_template and print
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

print(text)
```

The output is:

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
你好，你是谁？<|im_end|>
<|im_start|>assistant
 thinking

</think>

我是一个AI助手，旨在帮助你解决问题<|im_end|>
<|im_start|>assistant
 thinking

</think>
```

Thinking mode on:

```python
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True
)

print(text)
```

The output is:

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
你好，你是谁？<|im_end|>
<|im_start|>assistant
 thinking

</think>

我是一个AI助手，旨在帮助你解决问题<|im_end|>
<|im_start|>assistant

```

Then we can define the preprocessing function `process_func`. For each sample, this function encodes the input and output text and returns an encoded dictionary for the model:

```python
system_prompt = '现在你要扮演皇帝身边的女人--甄嬛'

def process_func(example):
    MAX_LENGTH = 384    # The tokenizer splits one Chinese character into several tokens, so raise the maximum length a bit to keep the data complete
    input_ids, attention_mask, labels = [], [], []
    # Build the instruction part input. You can adjust and extend it based on the output format above
    instruction = tokenizer(
        f"<s><|im_start|>system\n现在你要扮演皇帝身边的女人--甄嬛<|im_end|>\n"
        f"<|im_start|>user\n{example['instruction'] + example['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n thinking\n\n</think>\n\n",
        add_special_tokens=False
    )
    response = tokenizer(f"{example['output']}", add_special_tokens=False)
    # Join the input_ids of the instruction and response parts
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # We also attend to the eos token, so set it to 1
    # Build the labels
    # For the instruction part, use -100 to ignore its loss; for the response part, keep its input_ids as labels
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]
    # If the total length goes above the maximum length, truncate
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

## 5. Load the Tokenizer and the Half-Precision Model (model)

`tokenizer` is the tool that turns text into numbers the model (`model`) understands. `model` is the core part that generates text from these numbers.

Load `model` in half precision. If your GPU is newer, you can load it in `torch.bfolat` form. For a custom model, you must set `trust_remote_code=True` to make sure that loading the custom code does not raise an error.

```python
model_path = 'Qwen/Qwen3-30B-A3B'

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto",
                                             torch_dtype=torch.bfloat16,
                                             trust_remote_code=True)
```

> Note: change this to your own model path.

To check the model structure, print the model:

```python
print(model)
```

The output is:

```text
Qwen3MoeForCausalLM(
  (model): Qwen3MoeModel(
    (embed_tokens): Embedding(151936, 2048)
    (layers): ModuleList(
      (0-47): 48 x Qwen3MoeDecoderLayer(
        (self_attn): Qwen3MoeAttention(
          (q_proj): Linear(in_features=2048, out_features=4096, bias=False)
          (k_proj): Linear(in_features=2048, out_features=512, bias=False)
          (v_proj): Linear(in_features=2048, out_features=512, bias=False)
          (o_proj): Linear(in_features=4096, out_features=2048, bias=False)
          (q_norm): Qwen3MoeRMSNorm((128,), eps=1e-06)
          (k_norm): Qwen3MoeRMSNorm((128,), eps=1e-06)
        )
        (mlp): Qwen3MoeSparseMoeBlock(
          (gate): Linear(in_features=2048, out_features=128, bias=False)
          (experts): ModuleList(
            (0-127): 128 x Qwen3MoeMLP(
              (gate_proj): Linear(in_features=2048, out_features=768, bias=False)
              (up_proj): Linear(in_features=2048, out_features=768, bias=False)
              (down_proj): Linear(in_features=768, out_features=2048, bias=False)
              (act_fn): SiLU()
            )
          )
        )
        (input_layernorm): Qwen3MoeRMSNorm((2048,), eps=1e-06)
        (post_attention_layernorm): Qwen3MoeRMSNorm((2048,), eps=1e-06)
      )
    )
    (norm): Qwen3MoeRMSNorm((2048,), eps=1e-06)
    (rotary_emb): Qwen3MoeRotaryEmbedding()
  )
  (lm_head): Linear(in_features=2048, out_features=151936, bias=False)
)

```

The model structure of `Qwen3MoeForCausalLM` is printed above. You can see that `self_attn` and `mlp` are the two main modules. So you can use these two modules as the `target_modules` of **LoRA** fine-tuning. They include `q_proj`, `k_proj`, `v_proj`, `o_proj`, and `gate_proj`, `up_proj`, and `down_proj`.

We usually fine-tune only `q_proj`, `k_proj`, `v_proj`, `o_proj` in the `self_attn` module. In this tutorial we also fine-tune these four modules. If you are interested, try adding the three `proj` modules in `mlp`.

## 6. Define LoraConfig

The `LoraConfig` class sets the LoRA fine-tuning parameters. You can set many parameters, but the main ones are few. Here is a short note. If you are interested, read the source code.

- `task_type`: the model type.
- `target_modules`: the names of the model layers to train. These are mainly the layers in the `attention` part. The layer names differ between models. You can pass an array, a string, or a regular expression.
- `r`: the rank of `LoRA`. See the `LoRA` principle for details.
- `lora_alpha`: `LoRA alaph`. See the `LoRA` principle for details.
- `lora_dropout`: the `Dropout` rate of the `LoRA` layers. It prevents overfitting. See the `LoRA` principle for details.

What is the `LoRA` scale? It is not `r` (the rank). The scale is `lora_alpha/r`, so in this `LoraConfig` the scale is 4 times.

```python
from peft import LoraConfig, TaskType, get_peft_model

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], # You can add more target_modules to fine-tune
    inference_mode=False,     # Training mode
    r=8,                      # LoRA rank
    lora_alpha=32,            # LoRA alaph. See the LoRA principle for details
    lora_dropout=0.1          # Dropout rate
)
```

## 7. Custom TrainingArguments Parameters

The `TrainingArguments` class sets the config parameters of the fine-tuning process. The source code of this class also explains each parameter. You can explore it yourself. Here is a short note on a few common ones.

- `output_dir`: the model output path.
- `per_device_train_batch_size`: the `batch_size`, as the name says.
- `gradient_accumulation_steps`: gradient accumulation. If your VRAM is small, set `batch_size` smaller and raise the gradient accumulation.
- `logging_steps`: how many steps before one `log` output.
- `num_train_epochs`: the `epoch` count, as the name says.
- `gradient_checkpointing`: gradient check. Once you turn it on, the model must run `model.enable_input_require_grads()`. You can explore the principle yourself. We do not cover it here.

```python
args = TrainingArguments(
    output_dir="./output/Qwen3_30B_A3B_lora",
    per_device_train_batch_size=16,
    gradient_accumulation_steps=1,
    logging_steps=10,
    num_train_epochs=1,
    save_steps=100,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
)
```

## 8. SwanLab Visualization

### SwanLab Overview

![SwanLab run overview for the Qwen3-30B-A3B fine-tuning](/images/qwen3/06-02.webp)

[SwanLab](https://github.com/swanhubx/swanlab) is an open-source model training logging tool for AI researchers. It gives training visualization, automatic logging, hyperparameter logging, experiment comparison, and multi-person collaboration. On `SwanLab`, a researcher can find training problems from clear visual charts, compare several experiments for research ideas, and share an online link and run multi-person training based on an organization. This breaks down team communication barriers.

**Why log training**

Compared with software development, model training is more like experimental science. Behind a high-quality model there are often thousands of experiments. A researcher tries, logs, and compares again and again, and builds experience, to find the best model structure, hyperparameters, and data ratio. In all of this, how to log and compare well is critical to research efficiency.

### Instantiate SwanLabCallback

First register an account on the [SwanLab site](https://swanlab.cn/), then at the training init stage choose

`(2) Use an existing SwanLab account` and log in with your private API Key.

SwanLab is already integrated with Transformers. Add a SwanLabCallback instance to the callbacks parameter of the Trainer, and it logs the hyperparameters and training metrics automatically. The simplified code is:

```python
import swanlab
from swanlab.integration.transformers import SwanLabCallback

swanlab_callback = SwanLabCallback(
    project="Qwen3-8B",
    experiment_name="Qwen3-30B-A3B-Lora"
)
```

## 9. Train with Trainer

We use the `Trainer` class to manage the training process. `TrainingArguments` sets the training parameters. `Trainer` runs the actual training logic.

```python
trainer = Trainer(
    model=model,                 # The model to train
    args=args,                   # The training parameters
    train_dataset=tokenized_id,  # The training dataset
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback]
    # The data collator
)
trainer.train()                  # Start training
```

The progress bar below means training started:

![Training progress bar](/images/qwen3/06-03.webp)

<br>

## 10. Training Result Demo

Visit the visual training process: [Qwen3-8B/Qwen3_30B_A3B-Lora](https://swanlab.cn/@datawhale-kmno4/Qwen3-Lora/overview)

Check the final training result on SwanLab:

You can see that after 1 epoch, the loss of the fine-tuned Qwen3-30B-A3B drops to a good level.

![Final training loss](/images/qwen3/06-04.webp)

At this point you finished the Qwen3-30B-A3B Lora fine-tuning training. To strengthen the fine-tuning effect, try adding more training data.

<br>

## 11. Load LoRA Weights for Inference

After training, load the `LoRA` weights for inference like this:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

model_path = 'Qwen/Qwen3-30B-A3B'
lora_path = 'output/Qwen3_30B_A3B_lora/checkpoint-234' # Change this to your lora output checkpoint address

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


# Load the model
model = AutoModelForCausalLM.from_pretrained(model_path,
                                            device_map="auto",
                                            torch_dtype=torch.bfloat16,
                                            trust_remote_code=True).eval()

# Load the lora weights
model = PeftModel.from_pretrained(model, model_id=lora_path)
prompt = "你是谁？"
system_prompt = "现在你要扮演皇帝身边的女人--甄嬛"
print("prompt: ", prompt)
print("system_prompt: ", system_prompt)

inputs = tokenizer.apply_chat_template([{"role": "system", "content": system_prompt},
                                        {"role": "user", "content": prompt}],
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True
                                       ).to(model.device)  # Move inputs to the model device to keep the device consistent


gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
    outputs = outputs[:, inputs['input_ids'].shape[1]:]
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

```text
prompt:  你是谁？
system_prompt:  现在你要扮演皇帝身边的女人--甄嬛
我是甄嬛，家父是大理寺少卿甄远道。
```

> Remember to change this to your own model path.

> If you see the error `Some parameters are on the meta device because they were offloaded to the cpu.`, shut down the instance. After restart, run this code alone.
