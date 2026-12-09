---
title: "Qwen3-1.7B Medical Reasoning Dialogue Fine-Tuning"
description: "Full-parameter fine-tune Qwen3-1.7B on a medical dataset for DeepSeek R1 style reasoning replies, tracked with SwanLab."
---

![Qwen3 banner](/images/qwen3/09-01.webp)

[Qwen3](https://www.modelscope.cn/models?name=qwen3&page=1) is a recently open-sourced large language model from the Alibaba Tongyi Lab. At release it topped the open-source LLM leaderboard. The Qwen model series also passed LLaMA to become the most popular open-source LLM on HuggingFace.

![Qwen3 ranking](/images/qwen3/09-02.webp)

Whether for research study or for deployment, Qwen is becoming one of the best options for developers.

So using Qwen3 as the base large model and **full-parameter fine-tuning** to build vertical domain chat, and even to **support DeepSeek R1 / QwQ style dialogue with a reasoning process**, is a good starter task for learning **LLM fine-tuning**.

In this page we use the [Qwen3-1.7b](https://www.modelscope.cn/models/Qwen/Qwen3-1.7B) model on the [delicate_medical_r1_data](https://modelscope.cn/datasets/krisfu/delicate_medical_r1_data) dataset for full-parameter fine-tuning. The goal is to make the fine-tuned Qwen3 give DeepSeek R1 style reasoning replies to medical questions. The training uses tools such as transformers and datasets, and it uses [SwanLab](https://swanlab.cn) to monitor the training process and evaluate the model.

> Full-parameter fine-tuning needs about 32GB of VRAM. If your VRAM is not enough, use Qwen3-0.6b, or LoRA fine-tuning.

- **Code**: see section 5 of this page for the full code

- **Experiment log process**: [qwen3-1.7B-linear - SwanLab](https://swanlab.cn/@ZeyiLin/qwen3-sft-medical/runs/agps0dkifth5l1xytcdyk/chart), or search "qwen3-sft-medical" in the [SwanLab baseline community](https://swanlab.cn/benchmarks)

- **Model**: [Modelscope](https://modelscope.cn/models/Qwen/Qwen3-1.7B)

- **Dataset**: [delicate_medical_r1_data](https://modelscope.cn/datasets/krisfu/delicate_medical_r1_data)

- **SwanLab**: [https://swanlab.cn](https://swanlab.cn)

## Knowledge point: what is full-parameter fine-tuning?

Large model full-parameter fine-tuning updates and optimizes **all parameters** of a pretrained large model. It differs from partial-parameter fine-tuning and LoRA fine-tuning.

This method backpropagates gradients through the **entire model weights** (including the low-level word embeddings, the middle feature extraction layers, and the top task adaptation layers) on the downstream task data. This makes the whole model fit the new task. **Compared with fine-tuning only some parameters**, full-parameter fine-tuning uses the generalization ability of the pretrained model more fully and adapts deeply to the specific task. **It usually performs better when the data differs a lot or the task is more complex.**

![Full-parameter fine-tuning](/images/qwen3/09-03.webp)

However, full-parameter fine-tuning often needs more compute and storage, and it has an **overfitting risk** (especially on small datasets). In practice, people often combine learning rate adjustment, parameter group optimization, or regularization to reduce these problems.

Full-parameter fine-tuning is mostly used in scenarios with high model performance needs, such as professional domain knowledge Q&A or high-precision text generation.

For more fine-tuning techniques, see: https://zhuanlan.zhihu.com/p/682082440

Now the hands-on part:

## 1. Environment install

This case is based on **Python>=3.8**. Install Python on your computer.

Also, your computer must have at least one NVIDIA/Ascend GPU (about **32GB** of VRAM is enough to run).

We need to install these Python libraries. Before that, make sure that pytorch and CUDA are installed in your environment:

```
swanlab
modelscope==1.22.0
transformers>=4.50.0
datasets==3.2.0
accelerate
pandas
addict
```

One-line install command:

```bash
pip install swanlab modelscope==1.22.0 "transformers>=4.50.0" datasets==3.2.0 accelerate pandas addict
```

> This case was tested with modelscope==1.22.0, transformers==4.51.3, datasets==3.2.0, peft==0.11.1, accelerate==1.6.0, swanlab==0.5.7

## 2. Prepare the dataset

This case uses the [delicate_medical_r1_data](https://modelscope.cn/datasets/krisfu/delicate_medical_r1_data) dataset. It is mainly used for medical dialogue models.

The dataset has more than 2000 rows. Each row has six columns: Instruction, question, think, answer, metrics:

![Dataset columns](/images/qwen3/09-04.webp)

Here we take only the three columns `question`, `think`, `answer`:

- `question`: the question the user asks, which is the model input.
- `think`: the thinking process of the model. If you used DeepSeek R1, this is the thinking process at the start of the reply.
- `answer`: the reply content after the model finishes thinking.

Our training task is to make the fine-tuned large model give the user a combined `think` + `answer` reply based on `question`. The think and answer parts show up differently on the web page.

After we clear up the need, we design a dataset example like this:

```json
{
"question": "我父亲刚刚被诊断为活动性出血，医生说需要立即处理，我们该怎么做？", 
"think": "嗯，用户的问题是关于病人出现活动性出血时应采取哪些一般处理措施，...",
"answer": "首先，您父亲需要卧床休息，活动性出血期间暂时不要进食。为了...",
}
```

When the training code runs, it combines `think` and `answer` into one full reply in the format below:

```
 thinking
嗯，用户的问题是关于病人出现活动性出血时应采取哪些一般处理措施，...
</think>

首先，您父亲需要卧床休息，活动性出血期间暂时不要进食。为了...
```

---

Next we download the dataset and do the needed format conversion.

This flow is simple. Run the code below:

```python
from modelscope.msdatasets import MsDataset
import json
import random

random.seed(42)

ds = MsDataset.load('krisfu/delicate_medical_r1_data', subset_name='default', split='train')
data_list = list(ds)
random.shuffle(data_list)

split_idx = int(len(data_list) * 0.9)

train_data = data_list[:split_idx]
val_data = data_list[split_idx:]

with open('train.jsonl', 'w', encoding='utf-8') as f:
    for item in train_data:
        json.dump(item, f, ensure_ascii=False)
        f.write('\n')

with open('val.jsonl', 'w', encoding='utf-8') as f:
    for item in val_data:
        json.dump(item, f, ensure_ascii=False)
        f.write('\n')

print(f"The dataset has been split successfully.")
print(f"Train Set Size：{len(train_data)}")
print(f"Val Set Size：{len(val_data)}")
```

After it finishes, a training set `train.jsonl` and a validation set `val.jsonl` appear under your code directory.

The dataset part is done.

## 3. Load the model

Here we use modelscope to download the Qwen3-1.7B model (modelscope is in China, so download speed and stability are fine), then load it into Transformers for training:

```python
from modelscope import snapshot_download, AutoTokenizer
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq

# Download the Qwen model from modelscope to the local directory
model_dir = snapshot_download("Qwen/Qwen3-1.7B", cache_dir="./", revision="master")

# Load the model weights with Transformers
tokenizer = AutoTokenizer.from_pretrained("./Qwen/Qwen3-1.7B", use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("./Qwen/Qwen3-1.7B", device_map="auto", torch_dtype=torch.bfloat16)
```

## 4. Set up the training visualization tool

We use SwanLab to monitor the whole training process and evaluate the final model.

SwanLab is an open-source, light AI model training tracking and visualization tool for AI and deep learning developers. It gives a platform to track, log, compare, and collaborate on experiments. It is often called "China's Weights & Biases + Tensorboard". SwanLab supports both cloud and offline use, and it fits more than 30 AI training frameworks, from PyTorch, Transformers, and Lightning to LLaMA Factory and veRL.

![SwanLab overview one](/images/qwen3/09-05.webp)
![SwanLab overview two](/images/qwen3/09-06.webp)

Here we use the SwanLab and Transformers integration directly. For more usage, see the [official docs](https://link.zhihu.com/?target=https%3A//docs.swanlab.cn/zh/guide_cloud/integration/integration-huggingface-transformers.html):

```python
from transformers import TrainingArguments, Trainer

args = TrainingArguments(
    ...,
    report_to="swanlab",
    run_name="qwen3-1.7B",
)

trainer = Trainer(..., args=args)
```

If you use SwanLab for the first time, register an account at [https://swanlab.cn](https://link.zhihu.com/?target=https%3A//swanlab.cn/), copy your API Key on the user settings page, then at the start of training choose 【2】 and paste it in:

![SwanLab API Key login](/images/qwen3/09-07.webp)


## 5. Full code

The directory structure when training starts:

```
|--- train.py
|--- train.jsonl
|--- val.jsonl
```

train.py:

```python
import json
import pandas as pd
import torch
from datasets import Dataset
from modelscope import snapshot_download, AutoTokenizer
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
import os
import swanlab

os.environ["SWANLAB_PROJECT"]="qwen3-sft-medical"
PROMPT = "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。"
MAX_LENGTH = 2048

swanlab.config.update({
    "model": "Qwen/Qwen3-1.7B",
    "prompt": PROMPT,
    "data_max_length": MAX_LENGTH,
    })

def dataset_jsonl_transfer(origin_path, new_path):
    """
    Convert the raw dataset into a new dataset in the format needed for large model fine-tuning
    """
    messages = []

    # Read the old JSONL file
    with open(origin_path, "r") as file:
        for line in file:
            # Parse the json data of each line
            data = json.loads(line)
            input = data["question"]
            output = f" thinking{data["think"]}</think> \n {data["answer"]}"
            message = {
                "instruction": PROMPT,
                "input": f"{input}",
                "output": output,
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
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(
        f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\n{example['input']}<|im_end|>\n<|im_start|>assistant\n",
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
        max_new_tokens=MAX_LENGTH,
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response

# Download the Qwen model from modelscope to the local directory
model_dir = snapshot_download("Qwen/Qwen3-1.7B", cache_dir="/root/autodl-tmp/", revision="master")

# Load the model weights with Transformers
tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/Qwen/Qwen3-1.7B", use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("/root/autodl-tmp/Qwen/Qwen3-1.7B", device_map="auto", torch_dtype=torch.bfloat16)
model.enable_input_require_grads()  # Run this method when gradient checkpointing is enabled

# Load and process the dataset and the test set
train_dataset_path = "train.jsonl"
test_dataset_path = "val.jsonl"

train_jsonl_new_path = "train_format.jsonl"
test_jsonl_new_path = "val_format.jsonl"

if not os.path.exists(train_jsonl_new_path):
    dataset_jsonl_transfer(train_dataset_path, train_jsonl_new_path)
if not os.path.exists(test_jsonl_new_path):
    dataset_jsonl_transfer(test_dataset_path, test_jsonl_new_path)

# Get the training set
train_df = pd.read_json(train_jsonl_new_path, lines=True)
train_ds = Dataset.from_pandas(train_df)
train_dataset = train_ds.map(process_func, remove_columns=train_ds.column_names)

# Get the validation set
eval_df = pd.read_json(test_jsonl_new_path, lines=True)
eval_ds = Dataset.from_pandas(eval_df)
eval_dataset = eval_ds.map(process_func, remove_columns=eval_ds.column_names)

args = TrainingArguments(
    output_dir="/root/autodl-tmp/output/Qwen3-1.7B",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    eval_strategy="steps",
    eval_steps=100,
    logging_steps=10,
    num_train_epochs=2,
    save_steps=400,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=True,
    report_to="swanlab",
    run_name="qwen3-1.7B",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

trainer.train()

# Use the first 3 rows of the test set to look at the model subjectively
test_df = pd.read_json(test_jsonl_new_path, lines=True)[:3]

test_text_list = []

for index, row in test_df.iterrows():
    instruction = row['instruction']
    input_value = row['input']

    messages = [
        {"role": "system", "content": f"{instruction}"},
        {"role": "user", "content": f"{input_value}"}
    ]

    response = predict(messages, model, tokenizer)

    response_text = f"""
    Question: {input_value}

    LLM:{response}
    """
    
    test_text_list.append(swanlab.Text(response_text))
    print(response_text)

swanlab.log({"Prediction": test_text_list})

swanlab.finish()
```

The progress bar below means training started:

![Training progress bar](/images/qwen3/09-08.webp)


## 6. Training result demo

Check the final training result on SwanLab:

![Training result on SwanLab](/images/qwen3/09-09.webp)

You can see that the core metrics to watch are train loss and eval loss. There are also 3 LLM generation test results logged when training finishes.

Let us analyze. Use the **"Create line chart"** feature to put train loss and eval loss on one chart:

![Train loss and eval loss on one chart](/images/qwen3/09-10.webp)


Blue is train loss and green is eval loss. You can see the classic **overfitting** behavior: train loss drops in steps at each epoch change, while val loss drops in the first epoch but rises in the second. This matches the classic machine learning definition of overfitting.

This also shows that at the scale of 2000 rows, full-parameter fine-tuning for 1 epoch is enough. More epochs make the result worse.

---

So next let us look at the model generation result:

![Model generation result one](/images/qwen3/09-11.webp)

![Model generation result two](/images/qwen3/09-12.webp)

You can see that the fine-tuned model clearly has a thinking process, and it **adds think tags** before and after the thinking process.

The answer quality is good too. But I do not know much about medicine. If you study medicine, take a look as well.

One example:

```
Question: 医生，我最近胃部不适，听说有几种抗溃疡药物可以治疗，您能详细介绍一下这些药物的分类、作用机制以及它们是如何影响胃黏膜的保护与损伤平衡的吗？

LLM: thinking嗯，用户问的是抗溃疡药物的分类、作用机制，以及它们如何影响胃黏膜的保护和损伤平衡。首先，我需要回忆一下抗溃疡药物的主要分类。记得以前学过，抗溃疡药物通常分为几大类，比如抑酸药、胃黏膜保护剂、促胃动力药和抗幽门螺杆菌药物。可能还有其他类型，比如吸附剂之类的，但可能用户的问题里没有提到，所以可能不需要展开。

接下来，每个类别的具体药物例子。比如抑酸药，常见的有H2受体拮抗剂和质子泵抑制剂。比如雷尼替丁、奥美拉唑这些。作用机制是抑制胃酸分泌，特别是H2受体拮抗剂通过阻断组胺引起的胃酸分泌，而质子泵抑制剂直接作用于胃酸分泌的最后一步，抑制质子泵。这部分需要详细说明。

胃黏膜保护剂的话，比如硫糖铝、铋剂，它们的作用是形成保护层，或者促进黏液分泌，比如硫糖铝可能通过黏附在黏膜表面形成保护膜，而铋剂可能促进黏液分泌，同时可能有中和胃酸的作用？或者可能主要是中和作用？需要确认。另外，胶体果胶铋可能也是例子。

促胃动力药比如多潘立酮、西沙必利，作用是增强胃蠕动，减少胃酸反流，这样胃排空快，可能减少溃疡形成。但用户的问题里提到的是促进胃排空，所以这部分需要说明。

抗幽门螺杆菌的药物通常包括抗生素，比如阿莫西林、克拉霉素，但抗幽门螺杆菌药物可能还有三联或四联疗法，比如加上PPI和铋剂。需要提到这些药物的作用机制是抑制幽门螺杆菌的生长，比如抗生素杀灭细菌，而PPI可能同时抑制胃酸分泌，但如果是抗幽门螺杆菌药物的话，可能是指专门针对该病的药物，比如可能还有铋剂或者其他药物？

不过用户的问题里提到抗幽门螺杆菌药物，可能需要明确是单独针对幽门螺杆菌，还是包括抗生素和PPI。可能需要指出，抗幽门螺杆菌药物通常包括抗生素和PPI，而PPI本身是抑酸药。所以可能需要说明这些药物如何通过抑制胃酸分泌和杀灭细菌来减少溃疡。

然后，关于作用机制如何影响胃黏膜的保护和损伤平衡。比如，抑酸药减少胃酸，从而减少对黏膜的侵蚀，同时保护剂形成保护层，促进黏液分泌，增强黏膜屏障。促胃动力药通过增加胃蠕动，减少胃酸反流，从而保护黏膜。而抗幽门螺杆菌药物通过减少胃酸分泌和杀灭细菌，减少损伤因素。

可能需要检查是否有遗漏的药物分类，比如吸附剂如活性炭，或者中和剂如氢氧化铝，但用户的问题可能只关注主要的四类。另外，是否需要提到铋剂的其他作用，比如促进黏液分泌和前列腺素合成？比如胶体果胶铋可能含有前列腺素，增强黏液分泌。

在解释机制时，要确保每个药物的作用点和如何影响保护和损伤。例如，抑酸药直接减少胃酸，而保护剂形成物理屏障。促胃动力药通过改变胃排空模式，减少反流，从而减少损伤。抗幽门螺杆菌药物通过减少胃酸和杀灭病原体，两者都减少损伤。

可能需要确认每个药物的正确分类和例子是否正确，比如西沙必利是否属于促胃动力药，或者是否属于H2受体拮抗剂？西沙必利其实是属于促胃动力药，因为它的作用是增强胃排空。而奥美拉唑是PPI，属于抑酸药。需要确保这些分类正确。

另外，用户提到自己胃部不适，可能需要建议就医，但答案里已经包含这点，所以没问题。

总结下来，结构应该是先分类，再每个类别下的药物例子和作用机制，然后说明这些机制如何影响保护和损伤平衡。需要确保每个部分都清晰，逻辑连贯，并且覆盖用户的问题点。

</think>

当然可以。抗溃疡药物主要分为四类：抑酸药、胃黏膜保护剂、促胃动力药和抗幽门螺杆菌药物。抑酸药如H₂受体拮抗剂和质子泵抑制剂，它们的作用是减少胃酸的分泌，从而减轻对胃黏膜的损伤。胃黏膜保护剂如硫糖铝和胶体果胶铋，它们能帮助形成一层保护膜，覆盖在胃黏膜表面，减少胃酸和胃蛋白酶对黏膜的侵蚀。促胃动力药如多潘立酮和西沙必利，通过增强胃部的蠕动，减少胃内食物的滞留时间，从而降低溃疡的风险。抗幽门螺杆菌药物则通过抑制幽门螺杆菌的生长，减少其对胃黏膜的伤害。这些药物的共同目标是通过不同的机制来平衡胃黏膜的保护因素和损伤因素，帮助溃疡愈合。如果您有具体的症状或担心某种药物，可以告诉我，我会为您推荐合适的治疗方案。

```

At this point you finished the qwen3 fine-tuning.

## 7. Inference with the trained model

The trained model is saved in the `./output/Qwen3` folder by default.

The code to infer with the model is:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def predict(messages, model, tokenizer):
    device = "cuda"

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=2048)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response

# Load the tokenizer and model from the original download path
tokenizer = AutoTokenizer.from_pretrained("./output/Qwen3-1.7B/checkpoint-1000", use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("./output/Qwen3-1.7B/checkpoint-1000", device_map="auto", torch_dtype=torch.bfloat16)

test_texts = {
    'instruction': "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。",
    'input': "医生，我最近被诊断为糖尿病，听说碳水化合物的选择很重要，我应该选择什么样的碳水化合物呢？"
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

## Related links

- Code: see section 5 of this page for the full code, or [Github](https://github.com/Zeyi-Lin/Qwen3-Medical-SFT)
- Experiment log process: [qwen3-1.7B-linear - SwanLab](https://swanlab.cn/@ZeyiLin/qwen3-sft-medical/runs/agps0dkifth5l1xytcdyk/chart), or search "qwen3-sft-medical" in the [SwanLab baseline community](https://swanlab.cn/benchmarks)
- Model: [Modelscope](https://modelscope.cn/models/Qwen/Qwen3-1.7B)
- Dataset: [delicate_medical_r1_data](https://modelscope.cn/datasets/krisfu/delicate_medical_r1_data)
- SwanLab: [https://swanlab.cn](https://swanlab.cn)
