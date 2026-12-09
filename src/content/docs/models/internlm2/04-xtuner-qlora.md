---
title: "InternLM2-7B-chat XTuner QLoRA Fine-Tuning"
description: "Fine-tune InternLM2-7B-chat with XTuner QLoRA on a custom dataset, then convert and merge the adapter into the base model."
---

## Introduction to XTuner

<div align="center">
  <img src="https://github.com/InternLM/lmdeploy/assets/36994684/0cf8d00f-e86b-40ba-9b54-dc8f1bc6c8d8" alt="XTuner logo" width="300"/>
  <br /><br />
</div>

XTuner is a low cost large model training toolbox developed by the Shanghai AI Laboratory. XTuner is an efficient, flexible, and all round lightweight large model fine-tuning library. **8G** is enough. With a minimum of **8GB** of GPU memory, you can fine-tune the InternLM2-7B model and build your own AI assistant.

Repository address: https://github.com/InternLM/xtuner

### XTuner features

**Efficient**

- It supports pretraining and lightweight fine-tuning of large language models (LLM) and multimodal image-text models (VLM). XTuner supports fine-tuning a 7B model with 8GB of GPU memory. It also supports multi node and cross device fine-tuning of larger models (70B+).
- It automatically distributes high performance operators (such as FlashAttention and Triton kernels) to speed up training throughput.
- It is compatible with [DeepSpeed](https://github.com/microsoft/DeepSpeed) 🚀, so you can easily apply various ZeRO training optimization strategies.

**Flexible**

- It supports many large language models, including but not limited to [InternLM](https://huggingface.co/internlm), [Mixtral-8x7B](https://huggingface.co/mistralai), [Llama2](https://huggingface.co/meta-llama), [ChatGLM](https://huggingface.co/THUDM), [Qwen](https://huggingface.co/Qwen), and [Baichuan](https://huggingface.co/baichuan-inc).
- It supports pretraining and fine-tuning of the multimodal image-text model LLaVA. The model trained with XTuner, [LLaVA-InternLM2-20B](https://huggingface.co/xtuner/llava-internlm2-20b), performs very well.
- A carefully designed data pipeline is compatible with any data format. You can start quickly with open source data or your own data.
- It supports multiple fine-tuning algorithms such as [QLoRA](http://arxiv.org/abs/2305.14314), [LoRA](http://arxiv.org/abs/2106.09685), and full parameter fine-tuning, so users can make the best choice for their needs.

**All round**

- It supports incremental pretraining, instruction fine-tuning, and Agent fine-tuning.
- It predefines many open source chat templates and supports chat with open source models or models you trained.
- Trained models connect seamlessly to the deployment library [LMDeploy](https://github.com/InternLM/lmdeploy), the large scale evaluation library [OpenCompass](https://github.com/open-compass/opencompass), and [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).

## Environment preparation

Rent a machine with a 3090 or similar GPU with 24G of memory on the autodl platform. In the image selection, choose PyTorch-->2.0.0-->3.8(ubuntu20.04)-->11.8, as shown below.

Next, open the JupyterLab of the server you just rented, and open a terminal to start environment setup, model download, and the run demo.

![Screenshot of the machine configuration options](/images/internlm2/1.webp)

### Create the working directory

Create the working directory `/root/autodl-tmp/ft-learn` for this fine-tuning practice.

```
# Create the fine-tuning working directory
mkdir -p /root/autodl-tmp/ft-learn

# Create the fine-tuning dataset directory
mkdir -p /root/autodl-tmp/ft-learn/dataset

# Create the fine-tuning config file directory
mkdir -p /root/autodl-tmp/ft-learn/config

```

### Install dependencies

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Install python dependencies
pip install modelscope==1.9.5
pip install transformers==4.36.2
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
pip install transformers_stream_generator==0.0.4
pip install einops ujson
pip install protobuf
```

### Download the model with modelscope

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path of the model.

In the `Internlm2-7b-chat-web.ipynb` file, create a new code block and run it to download the `internlm2-chat-7b` model. The model download takes time, so we go straight ahead.

```
from modelscope import snapshot_download

model_dir = snapshot_download('Shanghai_AI_Laboratory/internlm2-chat-7b', cache_dir='/root/autodl-tmp', revision='master')
```

![Screenshot of the model download code block](/images/internlm2/3-3.webp)

### Install XTuner

```bash
git clone -b v0.1.14 https://github.com/InternLM/xtuner
cd xtuner
# Install XTuner from source
pip install -e '.[all]'
# After the install finishes, you can use xtuner in the command line
# Show the xtuner help
xtuner help
# Show the xtuner version
xtuner version
```

![Screenshot of the XTuner install output](/images/internlm2/4-1.webp)

## Dataset processing

I prepared the `心理大模型-职场焦虑语料.xlsx` (psychology large model workplace anxiety corpus) myself. The `gen_qa_json.py` file generates a `career_coach.jsonl` file from it.

Run `python /root/autodl-tmp/ft-learn/dataset/gen_qa_json.py` to generate the file. You can also follow my data corpus format and define your own dataset. The `gen_qa_json.py` file code is below:

```
import pandas as pd
import json

# Read the Excel file
excel_file = './心理大模型-职场焦虑语料.xlsx'  # Replace with the real Excel file path
df = pd.read_excel(excel_file)

# Set the system value
system_value = "你是一个专业的，经验丰富的有心理学背景的职场教练。你总是根据有职场焦虑的病人的问题提供准确、全面和详细的答案。"

# Organize the data into jsonL format
json_data = []
for index, row in df.iterrows():
    conversation = [
        {
            "system": system_value,
            "input": str(row['q']),
            "output": str(row['a'])
        }
    ]
    json_data.append({"conversation": conversation})

# Write the json data to a file
output_json_file = 'career_coach.jsonl'  # Replace with the real output file path
with open(output_json_file, 'w', encoding='utf-8') as f:
    json.dump(json_data, f, ensure_ascii=False)

print("JSONL文件生成成功！")


```

## Config file preparation

XTuner already includes many config files. You can view the available configs with XTuner.

```bash
xtuner list-cfg
```

Our base fine-tuned model is internLM2-chat-7b, so we can view which config files XTuner already supports under InternLM2.

```bash
xtuner list-cfg |grep internlm2
```

![Screenshot of the InternLM2 config list](/images/internlm2/4-2.webp)

```bash
# Copy the config file
xtuner copy-cfg internlm2_chat_7b_qlora_oasst1_e3 /root/autodl-tmp/ft-learn/config
# Rename the config file
mv /root/autodl-tmp/ft-learn/config/internlm2_chat_7b_qlora_oasst1_e3_copy.py  /root/autodl-tmp/ft-learn/config/internlm2_chat_7b_qlora_oasst1_e3_career_coach.py
```

After the copy, you must change several parameters in the config file.

```bash
# In PART 1
# Location of the pretrained model
pretrained_model_name_or_path = '/root/autodl-tmp/Shanghai_AI_Laboratory/internlm2-chat-7b'

# Location of the fine-tuning data
data_path = '/root/autodl-tmp/ft-learn/dataset/career_coach.jsonl'

# Maximum text length during training
max_length = 512

# Size of each training batch
batch_size = 2

# Maximum number of training epochs
max_epochs = 3

# Evaluation frequency
evaluation_freq = 500

# Questions used to evaluate the output (try to keep the evaluation questions consistent with the dataset question)
evaluation_inputs = [
'我感到在职场中压力很大，总是焦虑不安，怎么办？',
'我在工作中总是害怕失败，怎样克服这种恐惧？',
'我感觉同事对我的期望很高，让我感到压力很大，怎么处理？'
]


# In PART 3
# If you do not change this, the json file cannot be read directly
dataset=dict(type=load_dataset, path='json', data_files=dict(train=data_path))
# This must also be changed to None, otherwise you get a KeyError
dataset_map_fn=None

```

## Model fine-tuning

### Start fine-tuning

```bash
xtuner train /root/autodl-tmp/ft-learn/config/internlm2_chat_7b_qlora_oasst1_e3_career_coach.py  --deepspeed deepspeed_zero2
```

![Screenshot of the fine-tuning start](/images/internlm2/4-3.webp)

After training finishes, the parameter model is stored in the `/root/work_dirs/internlm2_chat_7b_qlora_oasst1_e3_career_coach/` directory.

### Convert the model to HF

```
# Create the folder for the model
mkdir -p /root/work_dirs/internlm2_chat_7b_qlora_oasst1_e3_career_coach/hf
# Add the environment variable
export MKL_SERVICE_FORCE_INTEL=1
# Convert the model
xtuner convert pth_to_hf /root/autodl-tmp/ft-learn/config/internlm2_chat_7b_qlora_oasst1_e3_career_coach.py /root/work_dirs/internlm2_chat_7b_qlora_oasst1_e3_career_coach/iter_51.pth/ /root/work_dirs/internlm2_chat_7b_qlora_oasst1_e3_career_coach/hf
```

### Merge the HF adapter into the LLM

```bash
mkdir -p /root/autodl-tmp/ft-learn/merged

export MKL_SERVICE_FORCE_INTEL=1
export MKL_THREADING_LAYER='GNU'

# Location of the original model parameters
export NAME_OR_PATH_TO_LLM=/root/autodl-tmp/Shanghai_AI_Laboratory/internlm2-chat-7b

# Location of the parameters in Hugging Face format
export NAME_OR_PATH_TO_ADAPTER=/root/work_dirs/internlm2_chat_7b_qlora_oasst1_e3_career_coach/hf

# Location of the final merged parameters
mkdir -p /root/autodl-tmp/ft-learn/merged/internlm2_cc_hf_merge
export SAVE_PATH=/root/autodl-tmp/ft-learn/merged/internlm2_cc_hf_merge


# Run the parameter Merge
xtuner convert merge \
    $NAME_OR_PATH_TO_LLM \
    $NAME_OR_PATH_TO_ADAPTER \
    $SAVE_PATH \
    --max-shard-size 2GB
```

![Screenshot of the adapter merge output](/images/internlm2/4-4.webp)

## Introduction to XTuner multi turn chat

When XTuner trains a multi turn chat model, it uses a more complete and efficient method, as shown below.

<div align="center">
<img src="https://github.com/LZHgrla/xtuner/assets/36994684/ec67b610-a3b2-4fa7-91ad-a9a235fdb820" alt="Diagram of how XTuner concatenates multi-turn chat sequences and computes loss in parallel" width="1100" />
</div>

We concatenate the multi turn chat, then input it to the model and compute the loss of each position in parallel. Only the loss of the Output part participates in the backward pass.

The multi turn chat dataset format in XTuner is shown below:

```json
[{
    "conversation":[
        {
            "system": "You are an AI asssistant."
            "input": "Hello?",
            "output": "Hello! How can I help you?"
        },
        {
            "input": "What's the date today?",
            "output": "Today is Monday, August 14, 2023."
        },
        {
            "input": "Thank you!",
            "output": "You are welcome."
        }
    ]
},
{
    "conversation":[
        {
            "system": "You are an AI asssistant."
            "input": "Hello?",
            "output": "Hello! How can I help you?"
        },
        {
            "input": "How's the weather today in Rosso?",
            "output": "The weather in Rosso on Wednesday, August 16th, is going to be cloudy for most of the day, together with moderate rain around noon."
        },
        {
            "input": "Thank you!",
            "output": "You are welcome."
        }
    ]
}]
```

The value of the "conversation" key in the dataset is a list. It stores the instruction and the real answer (GroundTruth) of each chat turn. To keep the format consistent, the "conversation" key in incremental pretraining datasets and single turn chat datasets also maps to a list, but that list has length 1. In a multi turn chat dataset, the "conversation" list has length n to hold n turns of chat content.

If you are interested in multi turn chat fine-tuning, you can also fine-tune data in the format above.

## Final words

The workplace anxiety data corpus mentioned in the XTuner fine-tuning steps in this section is the corpus I used when I fine-tuned an open source workplace coach large model. If you are interested, you can also look at my open source project [career_coach](https://github.com/BaiYu96/career_coach). A star is welcome. The data part of the project describes how to organize and generate multi turn chat data. In fact, it is the same as this tutorial.
