---
title: "Qwen3-8B LoRA Fine-Tuning with SwanLab"
description: "Fine-tune Qwen3-8B with LoRA on a role-play dataset, log the run with SwanLab, and load the LoRA weights for inference."
---

## Environment Setup

```bash
# Change to the Tsinghua mirror
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.25.0
pip install transformers==4.51.3
pip install accelerate==1.6.0
pip install datasets==3.5.1
pip install peft==0.15.2
pip install swanlab==0.5.7

```

> Some users may hit problems when they set up the environment. We prepared a Qwen3 image on the AutoDL platform. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/Qwen3***

## Model Download

```python
# model_download.py
# Remember to change cache_dir to your save path
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3-8B', cache_dir='请修改我！！！', revision='master')

print(f"模型下载完成，保存路径为：{model_dir}")  # "Model download finished, save path is:"
```

## Dataset Construction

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

All the example fine-tuning datasets are at [/dataset](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json)

## Data Preparation

The data for `LoRA` (`Low-Rank Adaptation`) training must be formatted and encoded before it goes into the model. First, encode the input text as `input_ids` and the output text as `labels`. The encoded result is a vector. First define a preprocessing function. For each sample, this function encodes both the input and output text and returns an encoded dictionary:

```python
def process_func(example):
    MAX_LENGTH = 1024 # Set the maximum sequence length to 1024 tokens
    input_ids, attention_mask, labels = [], [], [] # Initialize the return values
    # Fit the chat_template
    instruction = tokenizer(
        f"<s><|im_start|>system\n现在你要扮演皇帝身边的女人--甄嬛<|im_end|>\n"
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

`Qwen3` uses this `Chat Template` format:

Because `Qwen3` is a hybrid reasoning model, you can choose to enable thinking mode by hand.

Thinking mode off:

```python
messages = [
    {"role": "system", "content": "===system_message_test==="},
    {"role": "user", "content": "===user_message_test==="},
    {"role": "assistant", "content": "===assistant_message_test==="},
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
===system_message_test===<|im_end|>
<|im_start|>user
===user_message_test===<|im_end|>
<|im_start|>assistant
 thinking

</think>

===assistant_message_test===<|im_end|>
<|im_start|>assistant
 thinking

</think>
```

Thinking mode on:

```python
messages = [
    {"role": "system", "content": "===system_message_test==="},
    {"role": "user", "content": "===user_message_test==="},
    {"role": "assistant", "content": "===assistant_message_test==="},
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True
)
print(text)
```

```
<|im_start|>system
===system_message_test===<|im_end|>
<|im_start|>user
===user_message_test===<|im_end|>
<|im_start|>assistant
 thinking

</think>

===assistant_message_test===<|im_end|>
<|im_start|>assistant
```

## Load the Model and Tokenizer

```python
tokenizer = AutoTokenizer.from_pretrained('请修改我！！！/Qwen/Qwen3-8B')

model = AutoModelForCausalLM.from_pretrained('请修改我！！！/Qwen/Qwen3-8B', device_map="auto", torch_dtype=torch.bfloat16)
```

## Lora Config

You can set many parameters in the `LoraConfig` class. The important ones are below.

- `task_type`: the model type. Most `decoder_only` models today are causal language models, `CAUSAL_LM`.
- `target_modules`: the names of the model layers to train. These are mainly the layers in the `attention` part. The layer names differ between models.
- `r`: the rank of `LoRA`. It sets the dimension of the low-rank matrices. A smaller `r` means fewer parameters.
- `lora_alpha`: the scaling parameter. Together with `r`, it sets the strength of the `LoRA` update. The actual scale is `lora_alpha/r`. In this example it is `32 / 8 = 4` times.
- `lora_dropout`: the `dropout rate` applied to the `LoRA` layers. It prevents overfitting.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alpha
    lora_dropout=0.1 # Dropout rate
)
```

## Training Arguments

- `output_dir`: the model output path.
- `per_device_train_batch_size`: the `batch_size` on each card.
- `gradient_accumulation_steps`: gradient accumulation.
- `num_train_epochs`: the `epoch` count, as the name says.

```python
args = TrainingArguments(
    output_dir="./output/Qwen3_8B_LoRA", # Remember to change
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    logging_steps=10,
    num_train_epochs=3,
    save_steps=100,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
)
```

## SwanLab Overview

![SwanLab run overview for the Qwen3 LoRA fine-tuning](/images/qwen3/05-2.webp)

[SwanLab](https://github.com/swanhubx/swanlab) is an open-source model training logging tool for AI researchers. It gives training visualization, automatic logging, hyperparameter logging, experiment comparison, and multi-person collaboration. On `SwanLab`, a researcher can find training problems from clear visual charts, compare several experiments for research ideas, and share an online link and run multi-person training based on an organization. This breaks down team communication barriers.

**Why log training**

Compared with software development, model training is more like experimental science. Behind a high-quality model there are often thousands of experiments. A researcher tries, logs, and compares again and again, and builds experience, to find the best model structure, hyperparameters, and data ratio. In all of this, how to log and compare well is critical to research efficiency.

## Instantiate SwanLabCallback

First register an account on the [SwanLab site](https://swanlab.cn/), then at the training init stage choose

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

## Train with Trainer

```python
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_id,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback] # Pass in the swanlab_callback from before
)
trainer.train()
```

```
TrainOutput(global_step=699, training_loss=2.6425710331557988, metrics={'train_runtime': 879.9696, 'train_samples_per_second': 12.713, 'train_steps_per_second': 0.794, 'total_flos': 5.190619083415757e+16, 'train_loss': 2.6425710331557988, 'epoch': 2.990353697749196})
```

After training, open `SwanLab`. You can view the parameters logged during training and the visual training loss curve:

![SwanLab training loss curve for the Qwen3 LoRA run](/images/qwen3/05-1.webp)

The public link for the example training log is below, for reference.

[Chart | Qwen3-Lora/Qwen3-8B-LoRA-shufan.jiang](https://swanlab.cn/@datawhale-kmno4/Qwen3-Lora/runs/nwvcclgt7s1r57euwr0pm/chart)

## Load LoRA Weights for Inference

After you get any `checkpoints`, load the `lora` weights for inference:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

mode_path = '请修改我！！！/Qwen/Qwen3-8B'  # Remember to change
lora_path = './output/Qwen3_8B_lora/checkpoint-699' # Remember to change

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(mode_path)

# Load the Qwen3 base model
model = AutoModelForCausalLM.from_pretrained(mode_path, device_map="auto",torch_dtype=torch.bfloat16, trust_remote_code=True)

# Load the lora weights
model = PeftModel.from_pretrained(model, model_id=lora_path)

prompt = "你是谁？"
inputs = tokenizer.apply_chat_template(
                                    [{"role": "user", "content": "假设你是皇帝身边的女人--甄嬛。"},{"role": "user", "content": prompt}],
                                    add_generation_prompt=True,
                                    tokenize=True,
                                    return_tensors="pt",
                                    return_dict=True,
                                    enable_thinking=False
                                )

# Set the sampling parameters
gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
    outputs = outputs[:, inputs['input_ids'].shape[1]:]
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

```
我是甄嬛，家父是大理寺少卿甄远道。
```
