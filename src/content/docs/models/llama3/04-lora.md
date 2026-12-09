---
title: "LLaMA3 8B Instruct LoRA Fine-Tuning"
description: "Fine-tune LLaMA3-8B-Instruct with LoRA using transformers, peft, and the Trainer API."
---

This section briefly introduces how to fine-tune the LLaMA3-8B-Instruct model with Lora, based on frameworks such as transformers and peft. Lora is an efficient fine-tuning method. For a deeper look at its principle, see this blog: [Zhihu | Lora in simple terms](https://zhuanlan.zhihu.com/p/650197598).

This tutorial provides a [nodebook](https://github.com/datawhalechina/self-llm/blob/master/models/LLaMA3/LLaMA3-8B-Instruct%2520Lora.ipynb) file in the same directory, so you can learn more easily.

## Environment preparation

Rent a GPU machine with 24G of VRAM, such as a 3090, on the Autodl platform. Select the image `PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1` as shown below.
Next, open the JupyterLab of the server you just rented, and open a terminal in it to start environment setup, model download, and the run demo.

![Screenshot of the machine configuration options](/images/llama3/image-1.webp)

## Environment configuration

After the basic environment setup and local model deployment, you still need to install some third-party libraries. Use the following commands:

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

MAX_JOBS=8 pip install flash-attn --no-build-isolation
```

> Note: the flash-attn install is fairly slow and takes about ten-odd minutes.

> Some students may hit problems while configuring the environment. For that reason we prepared a LLaMA3 environment image on the AutoDL platform. This image works for all deployment environments in this repository. Click the link below and create an Autodl example directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-LLaMA3***

In this section of the tutorial, we place the fine-tuning dataset in the root directory [/dataset](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json).

## Model download

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name, and the parameter cache_dir is the model download path.

Create a new file named model_download.py under the path /root/autodl-tmp and enter the following content in it. Remember to save the file after you paste the code, as shown below. Run `python /root/autodl-tmp/model_download.py` to start the download. The model size is 15 GB, and the download takes about 2 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('LLM-Research/Meta-Llama-3-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

## Instruction set construction

Fine-tuning of an LLM usually means the instruction fine-tuning process. Instruction fine-tuning means that the fine-tuning data we use has the form:

```json
{
  "instruction": "回答以下用户问题，仅输出答案。",
  "input": "1+1等于几?",
  "output": "2"
}
```

Here, `instruction` is the user instruction. It tells the model which task it needs to finish. `input` is the user input. It is the input content that the user instruction needs. `output` is the output the model should give.

So our core training goal is to give the model the ability to understand and follow user instructions. Therefore, when we build the instruction set, we should build a task instruction set in a targeted way for our target task. For example, in this section we use the [Chat-甄嬛](https://github.com/KMnO4-zx/huanhuan-chat) project, co-opened by the author, as an example. Our goal is to build a personalized LLM that can mimic Zhen Huan's conversation style. So the instructions we build have the form:

```json
{
  "instruction": "你是谁？",
  "input": "",
  "output": "家父是大理寺少卿甄远道。"
}
```

All the instruction data we build is in the root directory.

## Data formatting

The data for `Lora` training must go through formatting and encoding before it is fed to the model for training. If you are familiar with the `Pytorch` model training flow, you know that we usually encode the input text as input_ids and encode the output text as `labels`. The encoded results are all multi-dimensional vectors. We first define a preprocessing function. This function encodes the input and output text of each sample and returns an encoded dictionary:

```python
def process_func(example):
    MAX_LENGTH = 384    # The Llama tokenizer splits one Chinese character into several tokens, so we raise the max length a bit to keep the data complete
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(f"<|start_header_id|>user<|end_header_id|>\n\n{example['instruction'] + example['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)  # add_special_tokens does not add special_tokens at the start
    response = tokenizer(f"{example['output']}<|eot_id|>", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # We care about the eos token too, so fill in 1
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]
    if len(input_ids) > MAX_LENGTH:  # Do a truncation
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
```

The `Prompt Template` format used by `Llama-3-8B-Instruct` is as follows:

```text
<|start_header_id|>system<|end_header_id|>
You are a helpful assistant<|eot_id|>'
<|start_header_id|>user<|end_header_id|>
你是谁？<|eot_id|>'
<|start_header_id|>assistant<|end_header_id|>
我是一个有用的助手。<|eot_id|>"
```

## Load the tokenizer and the half-precision model

The model loads in half precision. If your graphics card is fairly new, you can load it with `torch.bfolat`. For a custom model, you must set the `trust_remote_code` parameter to `True`.

```python
tokenizer = AutoTokenizer.from_pretrained('/root/autodl-tmp/LLM-Research/Meta-Llama-3-8B-Instruct', use_fast=False, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained('/root/autodl-tmp/LLM-Research/Meta-Llama-3-8B-Instruct', device_map="auto",torch_dtype=torch.bfloat16)
```

## Define LoraConfig

You can set many parameters in the `LoraConfig` class, but the main parameters are few. Here is a short explanation. If you are interested, you can read the source code directly.

- `task_type`: the model type
- `target_modules`: the names of the model layers to train. These are mainly the layers of the `attention` part. The layer names differ between models. You can pass an array, a string, or a regular expression.
- `r`: the rank of `lora`. See the `Lora` principle for details.
- `lora_alpha`: `Lora alaph`. See the `Lora` principle for its concrete effect.

What is the `Lora` scaling? It is of course not `r` (the rank). This scaling is `lora_alpha/r`. In this `LoraConfig`, the scaling is 4 times.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alaph, see the Lora principle for its concrete effect
    lora_dropout=0.1# Dropout ratio
)
```

## Customize TrainingArguments parameters

The source code of the `TrainingArguments` class also explains the concrete effect of each parameter. You can explore them yourself. Here we briefly cover a few common ones.

- `output_dir`: the model output path
- `per_device_train_batch_size`: as the name says, the `batch_size`
- `gradient_accumulation_steps`: gradient accumulation. If your VRAM is fairly small, you can set `batch_size` smaller and raise the gradient accumulation.
- `logging_steps`: after how many steps to output one `log`
- `num_train_epochs`: as the name says, the `epoch`
- `gradient_checkpointing`: gradient checkpointing. Once this is on, the model must run `model.enable_input_require_grads()`. You can explore the principle yourself. We do not cover it in detail here.

```python
args = TrainingArguments(
    output_dir="./output/llama3",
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

## Save the lora weights

```python
lora_path='./llama3_lora'
trainer.model.save_pretrained(lora_path)
tokenizer.save_pretrained(lora_path)
```

## Load the lora weights for inference

After training is done, you can load the `lora` weights for inference in the following way:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = '/root/autodl-tmp/LLM-Research/Meta-Llama-3-8B-Instruct'
lora_path = './llama3_lora' # lora weight path

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path)

# Load the model
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16)

# Load the lora weights
model = PeftModel.from_pretrained(model, model_id=lora_path, config=config)

prompt = "你是谁？"
messages = [
    # {"role": "system", "content": "现在你要扮演皇帝身边的女人--甄嬛"},
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

model_inputs = tokenizer([text], return_tensors="pt").to('cuda')

generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=512,
    do_sample=True,
    top_p=0.9, 
    temperature=0.5, 
    repetition_penalty=1.1,
    eos_token_id=tokenizer.encode('<|eot_id|>')[0],
)
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print(response)
```
