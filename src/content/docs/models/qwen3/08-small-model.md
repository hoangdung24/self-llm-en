---
title: "What the Qwen3 0.6B Model Is For"
description: "Why fine-tune a small model, and a full walkthrough of Qwen3-0.6B for text information extraction with LoRA and SwanLab."
---

# Large models are strong, so is fine-tuning still needed? What is the point of a 0.6B small model?

You use Deepseek-R1 or the newly released Qwen3 model every day. These models are strong, and the API service they offer meets daily use and company development needs. But think about a few simple questions:

1. Is the company data sensitive? Does it need to stay private?
1. Is the daily large model task very hard, and is a reasoning chain a hard need?
1. What is the concurrency of the large model API calls? How much money is spent each day?

For question 1, if the company data is sensitive, I suggest that you do not call the large model API of a provider. Even if the provider promises not to train on your data, your data still leaks (there is needless risk). Deploy the large model locally instead.

For question 2, if the large model scenario is very hard and a reasoning chain is a hard need, use the provider API. This makes sure the reasoning chain context does not run out of VRAM. If the problem is simple and a reasoning chain is not a hard need, deploy a small model locally.

For question 3, if the task is simple and the large model API concurrency is high, I suggest that you fine-tune a small model for the specific task and deploy it locally. This meets high concurrency and cuts the money spent. (Local deployment here assumes a single 4090 card.)

By now, you have thought about the three questions above and have an answer in mind. So I give a small case.

## The need for model fine-tuning

Say your company has a task to extract user information from complaint text. For example, you need to extract the user name, address, email, and complaint issue from the text below.

> This is just a small case. The data is bulk-made with a large model. Real complaint data is not this "clean and tidy".

INPUT:
```text
龙琳，宁夏回族自治区璐市城东林街g座 955491，邮箱 nafan@example.com。小区垃圾堆积成山，晚上噪音扰人清梦，停车难上加难，简直无法忍受！
```

OUTPUT:
```json
{
    "name": "龙琳",
    "address": "宁夏回族自治区璐市城东林街g座 955491",
    "email": "nafan@example.com",
    "question": "小区垃圾堆积成山，晚上噪音扰人清梦，停车难上加难，简直无法忍受！"
}
```

You can of course call the strongest Deepseek model R1, or the newly released strongest Alibaba model Qwen3-235B-A22B. These models extract information very well.

But there is a problem. If you have millions of rows of this data to process, calling the newest and best large model for all of it may cost tens of thousands of yuan. Also, if this complaint data, such as telecom complaint data or power grid complaint data, is sensitive, it cannot go to the public internet.

So, considering both data sensitivity and money spent, the best choice is to fine-tune a small model (such as Qwen3-0.6B). It meets high concurrency, keeps the data from leaking, keeps the extraction quality, and saves money.

So below, a small case walks you through fine-tuning the Qwen3-0.6B small model for a text information extraction task.

## Set up the environment and download the data

> Colab file address: https://colab.research.google.com/drive/18ByY11KVhIy6zWx1uKUjSzqeHTme-TtU?usp=drive_link

```python
!pip install datasets swanlab -q
```

```python
!wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=1a0sf5C209CLW5824TJkUM4olMy0zZWpg' -O fake_sft.json
```

## Process the data

```python
from datasets import Dataset
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, GenerationConfig
from peft import LoraConfig, TaskType, get_peft_model
import torch
```

```python
# Convert the JSON file to a CSV file
df = pd.read_json('fake_sft.json')
ds = Dataset.from_pandas(df)
ds[:3]
```

```python
model_id = "Qwen/Qwen3-0.6B"
```

```python
tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
tokenizer
```

The data format for `supervised-finetuning` (`sft`) of a large language model is as follows:

```json
{
  "instruction": "回答以下用户问题，仅输出答案。",
  "input": "1+1等于几?",
  "output": "2"
}
```

Here, `instruction` is the user instruction, and it tells the model the task to do. `input` is the user input, and it is the input content needed to do the user instruction. `output` is the output the model should give.

The goal of supervised fine-tuning is to give the model the ability to understand and follow user instructions. So when you build a dataset, build the data for your target task. For example, say the goal is to fine-tune a model that can role-play the dialogue style of Zhen Huan, using a large set of character dialogue data. The data example for this scenario is:

```json
{
  "instruction": "你父亲是谁？",
  "input": "",
  "output": "家父是大理寺少卿甄远道。"
}
```

`Qwen3` uses this `Chat Template` format:

Because `Qwen3` is a hybrid reasoning model, you can choose to enable thinking mode by hand.

Thinking mode off:


```python
messages = [
    {"role": "system", "content": "You are a helpful AI"},
    {"role": "user", "content": "How are you?"},
    {"role": "assistant", "content": "I'm fine, think you. and you?"},
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)
print(text)
```
```
<|im_start|>system
You are a helpful AI<|im_end|>
<|im_start|>user
How are you?<|im_end|>
<|im_start|>assistant
 thinking

</think>

I'm fine, think you. and you?<|im_end|>
<|im_start|>assistant
 thinking

</think>
```


The data for `LoRA` (`Low-Rank Adaptation`) training must be formatted and encoded before it goes into the model. First, encode the input text as `input_ids` and the output text as `labels`. The encoded result is a vector. First define a preprocessing function. For each sample, this function encodes both the input and output text and returns an encoded dictionary:


```python
def process_func(example):
    MAX_LENGTH = 1024 # Set the maximum sequence length to 1024 tokens
    input_ids, attention_mask, labels = [], [], [] # Initialize the return values
    # Fit the chat_template
    instruction = tokenizer(
        f"<s><|im_start|>system\n{example['system']}<|im_end|>\n"
        f"<|im_start|>user\n{example['instruction'] + example['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n thinking\n\n</think>\n\n",
        add_special_tokens=False
    )
    response = tokenizer(f"{example['output']}", add_special_tokens=False)
    # Join the input_ids of the instruction part and the response part, and add an eos token at the end as the end marker
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    # Attention mask. It shows the positions the model must attend to
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]
    # For the instruction, use -100 to mark these positions as no loss (the model does not need to predict this part)
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]
    if len(input_ids) > MAX_LENGTH:  # Truncate when over the maximum sequence length
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

```


```python
tokenized_id = ds.map(process_func, remove_columns=ds.column_names)
tokenized_id
```


```python
tokenizer.decode(tokenized_id[0]['input_ids'])
```

```python
tokenizer.decode(list(filter(lambda x: x != -100, tokenized_id[1]["labels"])))
```

## Load the model

Load the model and set LoraConfig.

```python
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto",torch_dtype=torch.bfloat16)
model
```


```
Qwen3ForCausalLM(
  (model): Qwen3Model(
    (embed_tokens): Embedding(151936, 1024)
    (layers): ModuleList(
      (0-27): 28 x Qwen3DecoderLayer(
        (self_attn): Qwen3Attention(
          (q_proj): Linear(in_features=1024, out_features=2048, bias=False)
          (k_proj): Linear(in_features=1024, out_features=1024, bias=False)
          (v_proj): Linear(in_features=1024, out_features=1024, bias=False)
          (o_proj): Linear(in_features=2048, out_features=1024, bias=False)
          (q_norm): Qwen3RMSNorm((128,), eps=1e-06)
          (k_norm): Qwen3RMSNorm((128,), eps=1e-06)
        )
        (mlp): Qwen3MLP(
          (gate_proj): Linear(in_features=1024, out_features=3072, bias=False)
          (up_proj): Linear(in_features=1024, out_features=3072, bias=False)
          (down_proj): Linear(in_features=3072, out_features=1024, bias=False)
          (act_fn): SiLU()
        )
        (input_layernorm): Qwen3RMSNorm((1024,), eps=1e-06)
        (post_attention_layernorm): Qwen3RMSNorm((1024,), eps=1e-06)
      )
    )
    (norm): Qwen3RMSNorm((1024,), eps=1e-06)
    (rotary_emb): Qwen3RotaryEmbedding()
  )
  (lm_head): Linear(in_features=1024, out_features=151936, bias=False)
)
```

```python
model.enable_input_require_grads() # Run this method when gradient checkpointing is enabled
```


## Lora Config

You can set many parameters in the `LoraConfig` class. The important ones are below.

- `task_type`: the model type. Most `decoder_only` models today are causal language models, `CAUSAL_LM`.
- `target_modules`: the names of the model layers to train. These are mainly the layers in the `attention` part. The layer names differ between models.
- `r`: the rank of `LoRA`. It sets the dimension of the low-rank matrices. A smaller `r` means fewer parameters.
- `lora_alpha`: the scaling parameter. Together with `r`, it sets the strength of the `LoRA` update. The actual scale is `lora_alpha/r`. In this example it is `32 / 8 = 4` times.
- `lora_dropout`: the `dropout rate` applied to the `LoRA` layers. It prevents overfitting.


```python
from peft import LoraConfig, TaskType, get_peft_model

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alaph. See the Lora principle for details
    lora_dropout=0.1# Dropout rate
)
config
```


```python
model = get_peft_model(model, config)
config
```


```python
model.print_trainable_parameters()  # The model trainable parameter ratio is only 0.8395%
```

> trainable params: 5,046,272 || all params: 601,096,192 || trainable%: 0.8395


## Training Arguments

- `output_dir`: the model output path.
- `per_device_train_batch_size`: the `batch_size` on each card.
- `gradient_accumulation_steps`: gradient accumulation.
- `num_train_epochs`: the `epoch` count, as the name says.


```python
args = TrainingArguments(
    output_dir="Qwen3_instruct_lora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    logging_steps=1,
    num_train_epochs=3,
    save_steps=50,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
)
```

## SwanLab Overview

[SwanLab](https://github.com/swanhubx/swanlab) is an open-source model training logging tool for AI researchers. It gives training visualization, automatic logging, hyperparameter logging, experiment comparison, and multi-person collaboration. On `SwanLab`, a researcher can find training problems from clear visual charts, compare several experiments for research ideas, and share an online link and run multi-person training based on an organization. This breaks down team communication barriers.

**Why log training**

Compared with software development, model training is more like experimental science. Behind a high-quality model there are often thousands of experiments. A researcher tries, logs, and compares again and again, and builds experience, to find the best model structure, hyperparameters, and data ratio. In all of this, how to log and compare well is critical to research efficiency.

`(2) Use an existing SwanLab account` and log in with your private API Key.

```python
import swanlab
from swanlab.integration.transformers import SwanLabCallback

# Instantiate SwanLabCallback
swanlab_callback = SwanLabCallback(
    project="Qwen3-Lora",  # Remember to change
    experiment_name="Qwen3-8B-LoRA-experiment"  # Remember to change
)
```


```python
import swanlab
from swanlab.integration.transformers import SwanLabCallback

# Instantiate SwanLabCallback
swanlab_callback = SwanLabCallback(
    project="Qwen3-Lora",
    experiment_name="Qwen3-0.6B-extarct-lora-2"
)
```


```python
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_id,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback]
)
```


```python
trainer.train()
```


## Test text


```python
prompt = "龙琳   ，宁夏回族自治区璐市城东林街g座 955491，nafan@example.com。小区垃圾堆积成山，晚上噪音扰人清梦，停车难上加难，简直无法忍受！太插件了阿萨德看见啊啥的健康仨都会撒娇看到撒谎的、"

messages = [
    {"role": "system", "content": "将文本中的name、address、email、question提取出来，以json格式输出，字段为name、address、email、question，值为文本中提取出来的内容。"},
    {"role": "user", "content": prompt}
]

inputs = tokenizer.apply_chat_template(messages,
                                       add_generation_prompt=True,
                                       tokenize=True,
                                       return_tensors="pt",
                                       return_dict=True,
                                       enable_thinking=False).to('cuda')

gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
    outputs = outputs[:, inputs['input_ids'].shape[1]:]
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```


```json
{
    "name": "龙琳",
    "address": "宁夏回族自治区璐市城东林街g座 955491",
    "email": "nafan@example.com",
    "question": "小区垃圾堆积成山，晚上噪音扰人清梦，停车难上加难，简直无法忍受！太插件了阿萨德看见啊啥的健康仨都会撒娇看到撒谎的、"
}
```
