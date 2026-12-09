---
title: "ChatGLM3-6B LoRA Fine-Tuning"
description: "Fine-tune ChatGLM3-6B with LoRA using transformers and peft, then reload the adapter for inference."
---

## Overview

In this section we briefly introduce how to fine-tune the ChatGLM3-6B-chat model with LoRA, based on frameworks such as transformers and peft. LoRA is an efficient fine-tuning method. For a deeper look at its principle, see the blog: [Zhihu | LoRA in depth](https://zhuanlan.zhihu.com/p/650197598).

The code script in this section is in the same directory, [ChatGLM3-6B-chat LoRA fine-tuning](https://github.com/datawhalechina/self-llm/blob/master/models/ChatGLM/06-ChatGLM3-6B-Lora%E5%BE%AE%E8%B0%83.py). Run the script to run the fine-tuning process. Note that the code here does not use a distributed framework. Fine-tuning the ChatGLM3-6B-Chat model needs at least 21G of VRAM or more, and you need to change the model path and the dataset path in the script file.

This tutorial provides a [nodebook](https://github.com/datawhalechina/self-llm/blob/master/models/ChatGLM/06-ChatGLM3-6B-Lora%E5%BE%AE%E8%B0%83.ipynb) file in the same directory to help you learn better.  
Thanks to the detailed explanation and tutorial: [transformers-code](https://github.com/zyds/transformers-code)

## Environment Setup

On top of the basic environment setup and the local model deployment, you also need to install some third-party libraries. You can use the commands below:

```bash
pip install transformers==4.37.2
pip install peft==0.4.0.dev0
pip install datasets==2.10.1
pip install accelerate==0.21.0
```

In this tutorial, we put the fine-tuning dataset in the root directory [/dataset](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.jsonl).

## Instruction Set Construction

LLM fine-tuning usually means the instruction fine-tuning process. Instruction fine-tuning means the fine-tuning data has this form:

```json
{
    "instrution":"回答以下用户问题，仅输出答案。",
    "input":"1+1等于几?",
    "output":"2"
}
```

Here `instruction` is the user instruction, which tells the model the task to complete. `input` is the user input, the content required to complete the user instruction. `output` is the output the model should give.

Our core training goal is to give the model the ability to understand and follow user instructions. So when we build the instruction set, we should build a task instruction set for our target task. For example, in this section we use the [Chat-Zhenhuan](https://github.com/KMnO4-zx/huanhuan-chat) project as an example. Our goal is a personalized LLM that can imitate the dialogue style of Zhenhuan. So our instruction has this form:

```json
{
    "instruction": "",
    "input":"你是谁？",
    "output":"家父是大理寺少卿甄远道。"
}
```
All the instruction data we build is in the root directory.

## Difference and Link Between QA and Instruction

QA means a question and answer form. Usually the user asks and the model gives an answer. Instruction comes from Prompt Engineering. It splits the question into two parts: Instruction describes the task, and Input describes the object to process.

Training data in QA format is usually used to train a model to answer knowledge-based questions. Training data in Instruction format is better for training a model to do a specific task. For example, for the question "please explain the difference between VC Yinqiao tablets and Shuanghuanglian oral liquid":
- QA format:
    ```
    指令（Instruction）： 
    输入（Input）：VC银翘片和双黄连口服液之间的区别是什么？
    ```

- Instruction format:
    ```
    指令（Instruction）：请解释下面两个药品之间的区别。
    输入（Input）：VC银翘片和双黄连口服液。
    ```
The instruction form may give the model better generalization, because it emphasizes the nature of the task, not only the specific input. Usually the instruction format and the QA format can convert to each other.

## Data Formatting

The data for `LoRA` training must be formatted and encoded before it goes into the model for training. If you know the `Pytorch` model training flow, you know that we usually encode the input text as input_ids and the output text as `labels`. The encoded results are multi-dimensional vectors. First we define a preprocessing function. This function encodes the input and output text of each sample and returns an encoded dictionary:

```python
def process_func(example):
    MAX_LENGTH = 512
    input_ids, labels = [], []
    instruction = tokenizer.encode(text="\n".join(["<|system|>", "现在你要扮演皇帝身边的女人--甄嬛", "<|user|>", 
                                    example["instruction"] + example["input"] + "<|assistant|>"]).strip() + "\n",
                                    add_special_tokens=True, truncation=True, max_length=MAX_LENGTH)

    response = tokenizer.encode(text=example["output"], add_special_tokens=False, truncation=True,
    max_length=MAX_LENGTH)

    input_ids = instruction + response + [tokenizer.eos_token_id]
    labels = [tokenizer.pad_token_id] * len(instruction) + response + [tokenizer.eos_token_id]
    pad_len = MAX_LENGTH - len(input_ids)
    input_ids += [tokenizer.pad_token_id] * pad_len
    labels += [tokenizer.pad_token_id] * pad_len
    labels = [(l if l != tokenizer.pad_token_id else -100) for l in labels]

    return {
        "input_ids": input_ids,
        "labels": labels
    }
```

After formatting, each piece of data that goes into the model is a dictionary with two key-value pairs, `input_ids` and `labels`. Here `input_ids` is the encoding of the input text, and `labels` is the encoding of the output text. After decode it should look like this:

```text
[gMASK]sop <|system|>
现在你要扮演皇帝身边的女人--甄嬛
<|user|>
这个温太医啊，也是古怪，谁不知太医不得皇命不能为皇族以外的人请脉诊病，他倒好，十天半月便往咱们府里跑。<|assistant|>
 你们俩话太多了，我该和温太医要一剂药，好好治治你们。
```

Why is it this form? Good question. Different models have different formatted inputs, so we need to look at the training source code of a deep model. LoRA fine-tuning should work best in the original model instruction fine-tuning form, so we still follow the original model input format. Here I put the source code link for you. If you are interested, you can explore it:

[hugging face ChatGLM3 repository](https://github.com/THUDM/ChatGLM3/blob/main/finetune_chatmodel_demo/preprocess_utils.py): the `InputOutputDataset` class in it.  
Also, you can refer to this repository for ChatGLM data processing: [LLaMA-Factory](https://github.com/KMnO4-zx/LLaMA-Factory/blob/main/src/llmtuner/data/template.py).


## Load the tokenizer and the half-precision model

Load the model in half precision. If your GPU is newer, you can load it with `torch.bfolat`. For a custom model, you must set the `trust_remote_code` argument to `True`.

```python
tokenizer = AutoTokenizer.from_pretrained('./model/chatglm3-6b', use_fast=False, trust_remote_code=True)

# Load the model in half precision. If your GPU is newer, you can load it with torch.bfolat
model = AutoModelForCausalLM.from_pretrained('./model/chatglm3-6b', trust_remote_code=True, torch_dtype=torch.half, device_map="auto")
```

## Define LoraConfig

The `LoraConfig` class can set many parameters, but the main ones are not many. Here is a short explanation. If you are interested, read the source code.

- `task_type`: the model type
- `target_modules`: the names of the model layers to train. These are mainly the layers in the `attention` part. Different models have different layer names. You can pass an array, a string, or a regular expression.
- `r`: the rank of `lora`. For details, see the `Lora` principle.
- `lora_alpha`: `Lora alpha`. For details, see the `Lora` principle.
- `modules_to_save` specifies the modules other than the ones split into lora. The other modules can be fully specified for training.

What is the `Lora` scaling? Of course it is not `r` (the rank). The scaling is `lora_alpha/r`. In this `LoraConfig` the scaling is 4 times.
The nature of this scaling does not change the LoRA parameter count. It does a broadcast multiplication of the parameter values inside, a linear scaling.

```python
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["query_key_value"],
    inference_mode=False, # Training mode
    r=8, # Lora rank
    lora_alpha=32, # Lora alpha. For details see the Lora principle
    lora_dropout=0.1# Dropout ratio
)
```

## Custom TrainingArguments Parameters

The source code of the `TrainingArguments` class also explains the role of each parameter. You can explore them yourself. Here is a short explanation of a few common ones.

- `output_dir`: the model output path
- `per_device_train_batch_size`: as the name says, the `batch_size`
- `gradient_accumulation_steps`: gradient accumulation. If your VRAM is small, you can set `batch_size` smaller and increase the gradient accumulation.
- `logging_steps`: after how many steps to output a `log`
- `num_train_epochs`: as the name says, the `epoch`
- `gradient_checkpointing`: gradient checkpointing. Once it is on, the model must run `model.enable_input_require_grads()`. You can explore the principle yourself. We do not go into it here.

```python
# Data collator. The GLM source repository repackaged its own data_collator, and we keep using it here.

data_collator = DataCollatorForSeq2Seq(
    tokenizer,
    model=model,
    label_pad_token_id=-100,
    pad_to_multiple_of=None,
    padding=False
)

args = TrainingArguments(
    output_dir="./output/ChatGLM",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    logging_steps=10,
    num_train_epochs=3,
    gradient_checkpointing=True,
    save_steps=100,
    learning_rate=1e-4,
)
```

### Train with Trainer

Put the model in, put the parameters set above in, put the dataset in, OK. Start training.

```python
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_id,
    data_collator=data_collator,
)
trainer.train()
```

## Model Inference

You can use this fairly classic way to infer.

```python
model.eval()
model = model.cuda()
ipt = tokenizer("<|system|>\n现在你要扮演皇帝身边的女人--甄嬛\n<|user|>\n {}\n{}".format("你是谁？", "").strip() + "<|assistant|>\n", return_tensors="pt").to(model.device)
tokenizer.decode(model.generate(**ipt, max_length=128, do_sample=True)[0], skip_special_tokens=True)
```

## Reload
A model fine-tuned with PEFT can be reloaded and infer with the method below:
- Load the source model and tokenizer.
- Use `PeftModel` to merge the source model and the PEFT fine-tuned parameters.

```python
from peft import PeftModel

model = AutoModelForCausalLM.from_pretrained("./model/chatglm3-6b", trust_remote_code=True, low_cpu_mem_usage=True)
tokenizer = AutoTokenizer.from_pretrained("./model/chatglm3-6b", use_fast=False, trust_remote_code=True)

p_model = PeftModel.from_pretrained(model, model_id="./output/ChatGLM/checkpoint-1000/")  # Load the LoRA weights from training

ipt = tokenizer("<|system|>\n现在你要扮演皇帝身边的女人--甄嬛\n<|user|>\n {}\n{}".format("你是谁？", "").strip() + "<|assistant|>\n", return_tensors="pt").to(model.device)
tokenizer.decode(p_model.generate(**ipt, max_length=128, do_sample=True)[0], skip_special_tokens=True)

```
