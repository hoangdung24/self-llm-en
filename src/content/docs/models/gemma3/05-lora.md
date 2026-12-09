---
title: "Gemma 3 4b-it LoRA Fine-Tuning"
description: "Fine-tune the Gemma 3 4b-it model with LoRA on the Huanhuan dataset and run inference with the LoRA weights."
---

In this section we briefly explain how to use frameworks such as transformers and peft to do LoRA fine-tuning of the gemma-3-4b-it model. We use the **Huanhuan dataset** from the [Chat-Zhenhuan](https://github.com/KMnO4-zx/huanhuan-chat) project, which the author open sourced with partners. The goal is to build a personalized LLM that can imitate the dialogue style of Zhenhuan. The dataset path is [`../../dataset/huanhuan.json`](https://github.com/datawhalechina/self-llm/blob/master/dataset/huanhuan.json).

> **LoRA** is an efficient fine-tuning method. For a deeper look at its principle, see this blog: [Zhihu | LoRA in simple terms](https://zhuanlan.zhihu.com/p/650197598).

> This tutorial also gives you a [**notebook** file (05-gemma-3-4b-it LoRA.ipynb)](05-gemma-3-4b-it%20LoRA.ipynb) in the same directory to help you learn better.

## Environment setup

The base development environment for the experiment is:

```
----------------
ubuntu 22.04
Python 3.12.3
cuda 12.4
pytorch 2.5.1
----------------
```
> This page assumes that the learner has installed the PyTorch (CUDA) environment above. Install it first if it is missing.

First, switch `pip` to a mirror for faster downloads. Then install the dependencies:

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Switch the pypi mirror to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Dependencies for LoRA fine-tuning
pip install peft==0.14.0        # Used for LoRA fine-tuning

# General dependencies
pip install modelscope==1.22.0    # Used for model download and management
#pip install transformers==4.49.0  # The Hugging Face model library, used to load and train models
# Download the transformers github repo, then run the command "pip install -e ." in the transformers folder
pip install sentencepiece==0.2.0  # Used to process text data
pip install accelerate==1.5.1    # Used for distributed training and mixed precision training
pip install datasets==3.3.2      # Used to load and process datasets
```

> Some students run into problems when they set up the environment. For them we prepared a gemma-3-4b-it image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-gemma3***

## Model download

`modelscope` is a model management and download tool. It supports fast model download from platforms such as ModelScope.

Here we use the `snapshot_download` function in `modelscope` to download the model. The first argument `model_name_or_path` is the model name or local path. The second argument `cache_dir` is the model download path. The third argument `revision` is the model version number.

Create a `model_download.py` file under the `/root/autodl-tmp` path and paste the code below into it. Save the file.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('LLM-Research/gemma-3-4b-it', cache_dir='./', revision='master')
```

> Note: remember to change cache_dir to your model download path.

Run `python /root/autodl-tmp/model_download.py` in the terminal to start the download. The model size is about 8.75GB. The download takes about 5 to 30 minutes.


## Instruction set construction

Fine-tuning of an LLM usually means the instruction fine-tuning process. Instruction fine-tuning means that the fine-tuning data has this form:

```json
{
  "instruction": "回答以下用户问题，仅输出答案。",
  "input": "1+1等于几?",
  "output": "2"
}
```

Here, `instruction` is the user instruction. It tells the model the task to finish. `input` is the user input, which is the input content needed to finish the user instruction. `output` is the output that the model should give.

Our core training goal is to give the model the ability to understand and follow user instructions. So when we build the instruction set, we should build a targeted task instruction set for our target task.

For example, in this section we use the [**Chat-Zhenhuan**](https://github.com/KMnO4-zx/huanhuan-chat) project, which the author open sourced with partners, as the example. Our goal is to build a personalized LLM that can imitate the dialogue style of Zhenhuan. So the instruction we build has this form:

```json
{
  "instruction": "你是谁？",
  "input": "",
  "output": "家父是大理寺少卿甄远道。"
}
```

All the instruction data we build is saved in the root directory.

## Data formatting

The data for `LoRA` training must be formatted and encoded before it is passed to the model for training. If you know the `Pytorch` model training flow, you know that we usually encode the input text as `input_ids` and the output text as `labels`. The encoded results are multi-dimensional vectors.

To get the Prompt Template of InternLM3-8b-Instruct, use the tokenizer to build messages and print them. Check the output format of chat_template.

```python
messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": '你好呀'},
            {"role": "assistant", "content": '有什么可以帮你的？'}
            ]
# Use chat_template to format and print the messages
print(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))


## The output is as follows

#<bos><start_of_turn>user
#You are a helpful assistant.

#你好呀<end_of_turn>
#<start_of_turn>model
#有什么可以帮你的？<end_of_turn>
#<start_of_turn>model
```

Then we can define the preprocessing function `process_func`. This function encodes the input and output text of each sample and returns an encoded dictionary for the model to use:

```python
system_prompt = '现在你要扮演皇帝身边的女人--甄嬛'

def process_func(example):
    MAX_LENGTH = 384    # The tokenizer splits a Chinese character into multiple tokens, so the maximum length must be relaxed a little to keep the data complete
    input_ids, attention_mask, labels = [], [], []
    # Build the input of the instruction part. Adjust and add to it by referring to the output format above.
    instruction = tokenizer(
        f"<s><|im_start|>system\n{system_prompt}<|im_end|>\n" 
        f"<|im_start|>user\n{example['instruction'] + example['input']}<|im_end|>\n"  
        f"<|im_start|>assistant\n",  
        add_special_tokens=False   
    )
    # Build the input of the model response part
    response = tokenizer(
        f"{example['output']}",
        add_special_tokens=False 
    )
    # Concatenate the input_ids of the instruction and response parts
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    # Concatenate the attention_mask of the instruction and response parts
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # Because the EOS token also needs attention, fill it with 1
    # Build the labels
    # For the instruction part, use -100 to ignore its loss calculation. For the response part, keep its input_ids as the labels.
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]  
    # If the total length is over the maximum length, truncate it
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

> Note: the `Prompt Template` format used by gemma-3-4b-it is as follows:

```text
<bos><start_of_turn>user
You are a helpful assistant.

你好呀<end_of_turn>
<start_of_turn>model
有什么可以帮你的？<end_of_turn>
<start_of_turn>model
```

## Load the tokenizer and the half precision model (model)

`tokenizer` is the tool that converts text into numbers that the model (`model`) can understand. `model` is the core part that generates text from these numbers.

Load `model` in half precision. If your GPU is newer, you can load it with `torch.bfolat`. For a custom model, you must set `trust_remote_code=True` to make sure that loading custom code does not raise an error.

```python
model_path = '/root/autodl-tmp/LLM-Research/gemma-3-4b-it'

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto",
                                             torch_dtype=torch.bfloat16, 
                                             trust_remote_code=True)
```

> Note: remember to change this to your own model path.

If you want to view the model structure, print the model:

```python
print(model)

# The output is as follows
'''
Gemma3ForConditionalGeneration(
  (vision_tower): SiglipVisionModel(
    (vision_model): SiglipVisionTransformer(
      (embeddings): SiglipVisionEmbeddings(
        (patch_embedding): Conv2d(3, 1152, kernel_size=(14, 14), stride=(14, 14), padding=valid)
        (position_embedding): Embedding(4096, 1152)
      )
      (encoder): SiglipEncoder(
        (layers): ModuleList(
          (0-26): 27 x SiglipEncoderLayer(
            (self_attn): SiglipSdpaAttention(
              (k_proj): Linear(in_features=1152, out_features=1152, bias=True)
              (v_proj): Linear(in_features=1152, out_features=1152, bias=True)
              (q_proj): Linear(in_features=1152, out_features=1152, bias=True)
              (out_proj): Linear(in_features=1152, out_features=1152, bias=True)
            )
            (layer_norm1): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
            (mlp): SiglipMLP(
              (activation_fn): PytorchGELUTanh()
              (fc1): Linear(in_features=1152, out_features=4304, bias=True)
              (fc2): Linear(in_features=4304, out_features=1152, bias=True)
            )
            (layer_norm2): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (post_layernorm): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
    )
  )
  (multi_modal_projector): Gemma3MultiModalProjector(
    (mm_soft_emb_norm): Gemma3RMSNorm((1152,), eps=1e-06)
    (avg_pool): AvgPool2d(kernel_size=4, stride=4, padding=0)
  )
  (language_model): Gemma3ForCausalLM(
    (model): Gemma3TextModel(
      (embed_tokens): Gemma3TextScaledWordEmbedding(262208, 2560, padding_idx=0)
      (layers): ModuleList(
        (0-33): 34 x Gemma3DecoderLayer(
          (self_attn): Gemma3Attention(
            (q_proj): Linear(in_features=2560, out_features=2048, bias=False)
            (k_proj): Linear(in_features=2560, out_features=1024, bias=False)
            (v_proj): Linear(in_features=2560, out_features=1024, bias=False)
            (o_proj): Linear(in_features=2048, out_features=2560, bias=False)
            (q_norm): Gemma3RMSNorm((256,), eps=1e-06)
            (k_norm): Gemma3RMSNorm((256,), eps=1e-06)
          )
          (mlp): Gemma3MLP(
            (gate_proj): Linear(in_features=2560, out_features=10240, bias=False)
            (up_proj): Linear(in_features=2560, out_features=10240, bias=False)
            (down_proj): Linear(in_features=10240, out_features=2560, bias=False)
            (act_fn): PytorchGELUTanh()
          )
          (input_layernorm): Gemma3RMSNorm((2560,), eps=1e-06)
          (post_attention_layernorm): Gemma3RMSNorm((2560,), eps=1e-06)
          (pre_feedforward_layernorm): Gemma3RMSNorm((2560,), eps=1e-06)
          (post_feedforward_layernorm): Gemma3RMSNorm((2560,), eps=1e-06)
        )
      )
      (norm): Gemma3RMSNorm((2560,), eps=1e-06)
      (rotary_emb): Gemma3RotaryEmbedding()
      (rotary_emb_local): Gemma3RotaryEmbedding()
    )
    (lm_head): Linear(in_features=2560, out_features=262208, bias=False)
  )
)
'''
```

Above we printed the model structure of `Gemma3Model`. You can see that `self_attn` and `mlp` inside it are the two main modules. So you can consider these two modules as the `target_modules` of the **LoRA** fine-tuning, including `q_proj`, `k_proj`, `v_proj`, `o_proj`, and `gate_proj`, `up_proj`, and `down_proj`.

Usually we only fine-tune `q_proj`, `k_proj`, `v_proj`, `o_proj` in the `self_attn` module. In this tutorial we also fine-tune these four modules as a demo. If you are interested, you can try to add fine-tuning of the three `proj` modules in `mlp` yourself.

## Define the LoraConfig

The `LoraConfig` class sets the LoRA fine-tuning parameters. It can set many parameters, but the main ones are few. Here is a simple explanation. If you are interested, you can read the source code directly.

- `task_type`: model type
- `target_modules`: the names of the model layers that need training. These are mainly the layers in the `attention` part. Different models have different layer names. You can pass an array, a string, or a regular expression.
- `r`: the rank of `LoRA`. See the `LoRA` principle for details.
- `lora_alpha`: `LoRA alpha`. See the `LoRA` principle for its specific effect.
- `lora_dropout`: the `Dropout` ratio of the `LoRA` layer, used to prevent overfitting. See the `LoRA` principle for its specific effect.

What is the `LoRA` scaling? Of course it is not `r` (the rank). This scaling is `lora_alpha/r`. In this `LoraConfig` the scaling is 4 times.

```python
from peft import LoraConfig, TaskType, get_peft_model

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, 
    target_modules=["q_proj", "k_proj","v_proj", "o_proj"], # You can add more target_modules to fine-tune yourself
    inference_mode=False,     # Training mode
    r=8,                      # LoRA rank
    lora_alpha=32,            # LoRA alpha. See the LoRA principle for its specific effect.
    lora_dropout=0.1          # Dropout ratio
)
```

## Customize the TrainingArguments parameters

The `TrainingArguments` class sets the configuration parameters in the fine-tuning training process. The source code of this class also explains the specific effect of each parameter. Of course you can explore it yourself. Here is a short explanation of a few common ones.

- `output_dir`: the output path of the model
- `per_device_train_batch_size`: as the name says, the `batch_size`, the batch size
- `gradient_accumulation_steps`: gradient accumulation. If your GPU memory is small, set `batch_size` smaller and increase the gradient accumulation.
- `logging_steps`: after how many steps to output a `log`
- `num_train_epochs`: as the name says, the `epoch`, the training rounds
- `gradient_checkpointing`: gradient checkpointing. Once this is enabled, the model must run `model.enable_input_require_grads()`. You can explore this principle yourself. We do not cover it in detail here.

```python
args = TrainingArguments(
    output_dir="/root/autodl-tmp/gemma-3-4b-it_lora_output",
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

We use the `Trainer` class to manage the training process. `TrainingArguments` sets the training parameters. `Trainer` handles the actual training logic.

```python
trainer = Trainer(
    model=model,                 # The model to train
    args=args,                   # The training parameters
    train_dataset=tokenized_id,  # The training dataset
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),  # The data collator
)
trainer.train()                  # Start training
```
## Load the LoRA weights for inference

After training, you can load the `LoRA` weights for inference in this way:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel

model_path = '/root/autodl-tmp/LLM-Research/gemma-3-4b-it'
lora_path = '/root/autodl-tmp/LLM-Research/gemma-3-4b-it_lora_output/checkpoint-2790' # Change this to the LoRA output checkpoint address and the final epoch value 2796

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# Load the model
model = AutoModelForCausalLM.from_pretrained(model_path, 
                                             device_map="auto",
                                             torch_dtype=torch.bfloat16, 
                                             trust_remote_code=True).eval()

# Load the LoRA weights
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
                                       ).to(model.device)  # Move inputs to the device where the model is, to make sure the devices match


gen_kwargs = {"max_length": 2500, "do_sample": True, "top_k": 1}
with torch.no_grad():
    outputs = model.generate(**inputs, **gen_kwargs)
    outputs = outputs[:, inputs['input_ids'].shape[1]:]
    print("output: ", tokenizer.decode(outputs[0], skip_special_tokens=True))
```


> Note: remember to change this to your own model path.

> If the error `Some parameters are on the meta device because they were offloaded to the cpu.` appears, shut down the instance. After the restart, run only this code.
