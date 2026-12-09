---
title: "Phi-4 LoRA Fine-Tuning for Named Entity Recognition"
description: "Fine-tune Phi-4 with LoRA for named entity recognition and monitor training and evaluation with SwanLab."
---

This section briefly introduces how to fine-tune the Phi-4 model with LoRA based on frameworks such as transformers and peft, and how to apply it to a named entity recognition (NER) task. We also use [SwanLab](https://github.com/swanhubx/swanlab) to monitor the training process and evaluate the model performance.

![Weighted loss curve for the Phi-4 NER fine-tuning run](/images/phi4/image05-9.webp)

LoRA is an efficient fine-tuning method. For a deep look at its principles, see the blog post: [Zhihu | LoRA in simple terms](https://zhuanlan.zhihu.com/p/650197598).

This tutorial provides a [nodebook](04-Phi-4-Lora.ipynb) file in the same directory to help you learn better.

- Code: the full fine-tuning code part in the text, or `05-Phi-4-Lora-Ner.py` in this directory
- Training process visualization: [ZeyiLin/Phi-4-Lora-Ner](https://swanlab.cn/@ZeyiLin/Phi-4-NER-fintune/runs/mygq7su87kms6f8bqlzdi/chart)
- Model: [Phi-4](https://modelscope.cn/models/LLM-Research/phi-4)
- Dataset: [few_shot_ner_sft](https://huggingface.co/datasets/qgyd2021/few_shot_ner_sft)
- VRAM requirement: about 33GB. If VRAM is not enough, lower per_device_train_batch_size

<br>

## Table of Contents

- [Knowledge point: what is named entity recognition?](#knowledge-point-what-is-named-entity-recognition)
- [SwanLab introduction](#swanlab-introduction) 
- [1. Environment setup](#1-environment-setup)
- [2. Prepare the dataset](#2-prepare-the-dataset)
- [3. Load the model](#3-load-the-model)
- [4. Configure LoRA](#4-configure-lora)
- [5. Configure the SwanLab visualization tool](#5-configure-the-swanlab-visualization-tool)
- [6. Full fine-tuning code](#6-full-fine-tuning-code)
- [7. Training result demonstration](#7-training-result-demonstration)
- [8. Inference with the trained model](#8-inference-with-the-trained-model)
- [9. Related links](#9-related-links)

<br>

## Knowledge point: what is named entity recognition?

Named entity recognition (NER) is an NLP technique. It mainly identifies and classifies important information (keywords) mentioned in text. These entities can be person names, place names, organization names, dates, times, currency values, and so on. The goal of NER is to convert unstructured information in text into structured information, so that a computer can understand and process it more easily.

![NER example](/images/phi4/image05-1.webp)

NER is also a very practical technique. It has wide applications in many fields, including internet data annotation, search engines, recommendation systems, knowledge graphs, and healthcare.

<br>

## SwanLab introduction

![SwanLab logo](/images/phi4/image05-2.webp)

SwanLab is an open-source model training recording tool. People often call it "the Chinese version of Weights&Biases + Tensorboard". SwanLab targets AI researchers and provides training visualization, automatic log recording, hyperparameter recording, experiment comparison, and multi-person collaboration. On SwanLab, researchers can find training problems from intuitive visualization charts, compare multiple experiments to find research inspiration, and break down team communication barriers through online link sharing and organization-based multi-person collaborative training.

Official site: https://swanlab.cn/

Github: https://github.com/swanhubx/swanlab

**Why record training?**

Compared with software development, model training is more like an experimental science. Behind one high-quality model there are often thousands of experiments. Researchers must keep trying, recording, and comparing, and accumulate experience, to find the best model structure, hyperparameters, and data mix. In this process, how to record and compare efficiently is critical to improving research efficiency.

**What is the value of visualization?**

Machine learning model training often comes with a large amount of hyperparameter, metric, and log data. Much key information often exists in the middle of an experiment rather than at the end. If you do not visualize the continuous metrics with charts, you often miss the best moment to spot a problem, or even miss key information. Without visualization it is also hard to compare the differences between multiple experiments. Visualization also gives AI researchers a good basis for communication. Researchers can communicate, analyze, and optimize based on charts, instead of staring at dry terminal prints as before. This breaks down team communication barriers and improves overall R&D efficiency.

<br>

## 1. Environment setup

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

pip install modelscope==1.22.2  # For model download and management
pip install transformers==4.48.0  # Hugging Face model library, for loading and training models
pip install sentencepiece==0.2.0
pip install accelerate==1.3.0  # For distributed training and mixed precision training
pip install datasets==3.2.0  # For loading and processing datasets
pip install peft==0.14.0  # For LoRA fine-tuning
pip install swanlab==0.4.3  # For monitoring the training process and evaluating model performance
```

<br>

## 2. Prepare the dataset

This section uses the [few_shot_ner_sft](https://huggingface.co/datasets/qgyd2021/few_shot_ner_sft) dataset on HuggingFace. This dataset is mainly used to train named entity recognition models.

![few_shot_ner_sft dataset](/images/phi4/image05-3.webp)

few_shot_ner_sft is made of hundreds of thousands of records from different sources and of different types. It should be the most complete Chinese NER dataset I have seen.

For this training we do not need all of its data. We only take the first 5000 records of the cmeee dataset for training. This dataset is mainly used for medical entity recognition tasks. It contains nine entity type labels: dis (disease), sym (clinical manifestation), pro (medical procedure), equ (medical equipment), dru (drug), ite (medical test item), bod (body), dep (department), and mic (microorganism). An example of one record is below:

```json
{
    "text": 
    "（5）房室结消融和起搏器植入作为反复发作或难治性心房内折返性心动过速的替代疗法。",
    "entities": [
        {"start_idx": 3, "end_idx": 6, "entity_text": "房室结消融", "entity_label": "pro"},
        {"start_idx": 9, "end_idx": 12, "entity_text": "起搏器植入", "entity_label": "pro"},
        {"start_idx": 16, "end_idx": 32, "entity_text": "反复发作或难治性心房内折返性心动过速", "entity_label": "dis"}, {"start_idx": 35, "end_idx": 37, "entity_text": "替代疗法", "entity_label": "pro"}],
    "data_source": "cmeee",
    "split": "train"
}
```

Here `text` is the input text, and `entities` are the entities extracted from the text. Our goal is that after fine-tuning the large model can predict a json-formatted entity from a prompt made of text:

```
输入：非持续性室上性心动过速，不需其他治疗和（或）症状轻微。
大模型输出：{"entity_text":"非持续性室上性心动过速", "entity_label":"dis"}
```

The Chinese above means: Input is a medical sentence about a heart condition; the large model outputs a JSON entity with the text and the label `dis` (disease).

---

Now we download the dataset to the local directory. To download, go to [qgyd2021/few_shot_ner_sft - huggingface](https://huggingface.co/datasets/qgyd2021/few_shot_ner_sft/tree/main/data) and download cmeee.jsonl to the project root directory:

![Download cmeee.jsonl](/images/phi4/image05-4.webp)

<br>

## 3. Load the model

Here we use modelscope to download the Phi-4 model. modelscope is in China, so you can use the code below to download automatically without worrying about speed and stability. Then we load it into Transformers for training:

```python
from modelscope import snapshot_download, AutoTokenizer
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
import torch

model_id = "LLM-Research/phi-4"    
model_dir = "/root/autodl-tmp/LLM-Research/phi-4/"

# Download the GLM4 model from modelscope to the local directory
model_dir = snapshot_download(model_id, cache_dir="/root/autodl-tmp/", revision="master")

# Transformers loads the model weights
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True)
model.enable_input_require_grads()  # You must run this method when gradient checkpointing is enabled
```

<br>

## 4. Configure LoRA

```python
from peft import LoraConfig, TaskType, get_peft_model

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,  # Training mode
    r=64,  # Lora rank
    lora_alpha=16,  # Lora alaph, see the Lora principles for its specific effect
    lora_dropout=0.1,  # Dropout ratio
)

model = get_peft_model(model, config)
```

<br>

## 5. Configure the SwanLab visualization tool

SwanLab is already integrated with Transformers. To use it, add a SwanLabCallback instance to the callbacks parameter of Trainer. Then it records hyperparameters and training metrics automatically. The simplified code is:

```python
from swanlab.integration.transformers import SwanLabCallback
from transformers import Trainer

swanlab_callback = SwanLabCallback()

trainer = Trainer(
    ...
    callbacks=[swanlab_callback],
)
```

The first time you use SwanLab you must register an account on the [official site](https://swanlab.cn/), then copy your API Key from the [user settings](https://swanlab.cn/settings) page. When training starts and prompts for login, paste it. You do not need to log in again later:

![Copy the API Key from user settings](/images/phi4/image05-5.webp)

<br>

## 6. Full fine-tuning code

The directory structure when training starts:

```
|--- train.py
|--- cmeee.jsonl
```

The full code of `train.py` is below. Copy and paste it directly, then run `python train.py`:

```python
import json
import pandas as pd
import torch
from datasets import Dataset
from modelscope import snapshot_download, AutoTokenizer
from swanlab.integration.huggingface import SwanLabCallback
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
import os
import swanlab


def dataset_jsonl_transfer(origin_path, new_path):
    """
    Convert the original dataset into a new dataset in the data format required for large model fine-tuning
    """
    messages = []

    # Read the old JSONL file
    with open(origin_path, "r") as file:
        for line in file:
            # Parse the json data of each line
            data = json.loads(line)
            input_text = data["text"]
            entities = data["entities"]

            entity_sentence = ""
            for entity in entities:
                entity_json = dict(entity)
                entity_text = entity_json["entity_text"]
                entity_label = entity_json["entity_label"]

                entity_sentence += f"""{{"entity_text": "{entity_text}", "entity_label": "{entity_label}"}}"""

            if entity_sentence == "":
                entity_sentence = "没有找到任何实体"

            message = {
                "instruction": """
                你是一个文本实体识别领域的专家，你需要从给定的句子中提取
                - mic
                - dru
                - pro
                - ite
                - dis
                - sym
                - equ
                - bod
                - dep
                这些实体. 以 json 格式输出, 如 {"entity_text": "房室结消融", "entity_label": "procedure"} 
                注意: 
                1. 输出的每一行都必须是正确的 json 字符串. 
                2. 找不到任何实体时, 输出"没有找到任何实体". 
                """,
                "input": f"{input_text}",
                "output": entity_sentence,
            }

            messages.append(message)

    # Save the rebuilt JSONL file
    with open(new_path, "w", encoding="utf-8") as file:
        for message in messages:
            file.write(json.dumps(message, ensure_ascii=False) + "\n")


def process_func(example):
    """
    Preprocess the dataset
    """

    MAX_LENGTH = 384 
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(
        f"<|im_start|><im_sep>{example['instruction']}<|im_end|><|im_start|>user<im_sep>{example['input']}<|im_end|><|im_start|>assistant<im_sep>",
        add_special_tokens=False,
    )
    response = tokenizer(f"{example['output']}", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = (
        instruction["attention_mask"] + response["attention_mask"] + [1]
    )
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]
    if len(input_ids) > MAX_LENGTH:  # Truncate
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}   


def predict(messages, model, tokenizer):
    device = "cuda"
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=512
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print(response)

    return response


model_id = "LLM-Research/phi-4"    
model_dir = "/root/autodl-tmp/LLM-Research/phi-4"

# Download the Phi-4 model from modelscope to the local directory
model_dir = snapshot_download(model_id, cache_dir="/root/autodl-tmp/", revision="master")

# Transformers loads the model weights
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=torch.bfloat16)
model.enable_input_require_grads()  # You must run this method when gradient checkpointing is enabled

# Load and process the dataset and the test set
train_dataset_path = "cmeee.jsonl"
train_jsonl_new_path = "cmeee_train.jsonl"

if not os.path.exists(train_jsonl_new_path):
    dataset_jsonl_transfer(train_dataset_path, train_jsonl_new_path)

# Get the training set
total_df = pd.read_json(train_jsonl_new_path, lines=True)[:2000]  # Take only 2000 records
train_df = total_df[int(len(total_df) * 0.1):]
train_ds = Dataset.from_pandas(train_df)
train_dataset = train_ds.map(process_func, remove_columns=train_ds.column_names)


lora_rank = 64
lora_alpha = 16
lora_dropout = 0.1

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,  # Training mode
    r=lora_rank,  # Lora rank
    lora_alpha=lora_alpha,  # Lora alaph, see the Lora principles for its specific effect
    lora_dropout=lora_dropout,  # Dropout ratio
)

model = get_peft_model(model, config)

args = TrainingArguments(
    output_dir="./output/Phi4-NER",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    logging_steps=5,
    num_train_epochs=1,
    save_steps=100,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="none",
)

swanlab_callback = SwanLabCallback(
    project="Phi-4-NER-fintune",
    experiment_name="phi-4",
    description="使用Phi-4模型在qgyd2021/few_shot_ner_sft - cmeee.jsonl数据集上的前5000条数据进行微调，实现关键实体识别任务(医疗领域)。",
    config={
        "model": model_id,
        "model_dir": model_dir,
        "dataset": "https://huggingface.co/datasets/qgyd2021/few_shot_ner_sft",
        "sub_dataset": "cmeee.jsonl",
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
    },
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    callbacks=[swanlab_callback],
)

trainer.train()

# Test the model with 20 random records from the test set
# Get the test set
test_df = total_df[:int(len(total_df) * 0.1)].sample(n=5)

test_text_list = []
for index, row in test_df.iterrows():
    instruction = row['instruction']
    input_value = row['input']

    messages = [
        {"role": "system", "content": f"{instruction}"},
        {"role": "user", "content": f"{input_value}"}
    ]

    response = predict(messages, model, tokenizer)
    result_text = f"用户输入: {input_value} | 大模型输出: {response}"
    test_text_list.append(swanlab.Text(result_text))

swanlab.log({"Prediction": test_text_list})
swanlab.finish()
```

When you see the progress bar below, training has started:

![Training progress bar](/images/phi4/image05-6.webp)

<br>

## 7. Training result demonstration

Visit the training process visualization: [ZeyiLin/Phi-4-Lora-Ner](https://swanlab.cn/@ZeyiLin/Phi-4-NER-fintune/runs/mygq7su87kms6f8bqlzdi/chart)

View the final training result on SwanLab:

You can see that after 1 epoch, the loss of the fine-tuned Phi-4 dropped to a good level.

![Training loss curve](/images/phi4/image05-7.webp)

You can see that on some test samples, the fine-tuned Phi-4 gives accurate NER results:

![NER prediction examples](/images/phi4/image05-8.webp)

At this point you have finished the Phi-4 Lora fine-tuning training. If you want to strengthen the fine-tuning effect, you can try to increase the amount of training data.

<br>

## 8. Inference with the trained model

The trained Lora model is saved in the `./output/Phi4-NER/` directory by default. You can run inference with the code below:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def predict(messages, model, tokenizer):
    device = "cuda"

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response

model_dir = "/root/autodl-tmp/LLM-Research/phi-4"
lora_dir = "./output/Phi4-NER/checkpoint-112"

# Load the tokenizer and model from the original download path
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=torch.bfloat16)

# Load the trained Lora model
model = PeftModel.from_pretrained(model, model_id=lora_dir)

input_text = "肾静态显像观察到急性肾盂肾炎患儿肾瘢痕的阳性率达50%左右，瘢痕征的表现为肾影中单个或多个局部放射性缺损或减低区，多位于上下极，典型者呈楔形，宽面向外，使整个肾影变形。"
test_texts = {
    "instruction": """
                你是一个文本实体识别领域的专家，你需要从给定的句子中提取
                - mic
                - dru
                - pro
                - ite
                - dis
                - sym
                - equ
                - bod
                - dep
                这些实体. 以 json 格式输出, 如 {"entity_text": "房室结消融", "entity_label": "procedure"} 
                注意: 
                1. 输出的每一行都必须是正确的 json 字符串. 
                2. 找不到任何实体时, 输出"没有找到任何实体". 
                """,
    "input": f"{input_text}"
}

instruction = test_texts['instruction']
input_value = test_texts['input']

messages = [
    {"role": "system", "content": f"{instruction}"},
    {"role": "user", "content": f"{input_value}"}
]

response = predict(messages, model, tokenizer)
print(response)
```

The output is:

```
{"entity_text": "肾静态显像", "entity_label": "pro"}
{"entity_text": "急性肾盂肾炎", "entity_label": "dis"}
{"entity_text": "肾瘢痕", "entity_label": "sym"}
{"entity_text": "肾影中单个或多个局部放射性缺损或减低区", "entity_label": "sym"}
{"entity_text": "肾影", "entity_label": "sym"}
{"entity_text": "肾", "entity_label": "bod"}
```

<br>

## 9. Related links

- Code: the full fine-tuning code part in the text, or `05-Phi-4-Lora-Ner.py` in this directory
- SwanLab: [official site](https://swanlab.cn/), [Github](https://github.com/swanhubx/swanlab)
- Training process visualization: [ZeyiLin/Phi-4-Lora-Ner](https://swanlab.cn/@ZeyiLin/Phi-4-NER-fintune/runs/mygq7su87kms6f8bqlzdi/chart)
- Model: [Phi-4](https://modelscope.cn/models/LLM-Research/phi-4)
- Dataset: [few_shot_ner_sft](https://huggingface.co/datasets/qgyd2021/few_shot_ner_sft)
- VRAM requirement: about 33GB. If VRAM is not enough, lower per_device_train_batch_size
