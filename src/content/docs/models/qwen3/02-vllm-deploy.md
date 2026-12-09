---
title: "Qwen3-8B vLLM Deployment and Serving"
description: "Deploy Qwen3-8B with vLLM for offline inference and an OpenAI-compatible API server."
---

## vLLM Overview

The `vLLM` framework is an efficient inference and serving system for large language models. It has these features:

- **Efficient memory management**: Through the `PagedAttention` algorithm, `vLLM` manages the `KV` cache well. This cuts memory waste and speeds up the model.
- **High throughput**: `vLLM` supports asynchronous processing and continuous batching of requests. This raises inference throughput and speeds up text generation.
- **Ease of use**: `vLLM` integrates with `HuggingFace` models. It supports many popular large language models, so deployment and inference are simpler. It is compatible with the `OpenAI` `API` server.
- **Distributed inference**: The framework supports distributed inference on multiple `GPU`s. Model parallelism and efficient data communication raise the capacity for large models.
- **Open source**: `vLLM` is open source, so it has active community support. This makes it easy for developers to contribute and improve it.

## Environment Preparation

The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.4
pytorch 2.5.1
----------------
```

> This page assumes that you already set up the `Pytorch (cuda)` environment above. If not, install it first.

First, change the `pip` source to speed up downloads, then install the dependency packages.

```bash
python -m pip install --upgrade pip
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope
pip install vllm
```

> Some users may hit problems when they set up the environment. We prepared a Qwen3 image on the AutoDL platform. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/Qwen3***

## Model Download

Use the snapshot_download function in modelscope to download the model. The first parameter is the model name. The `cache_dir` parameter is the download path.

Create a `model_download.py` file and put the content below in it. Save the file after you paste the code.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('Qwen/Qwen3-8B', cache_dir='/root/autodl-tmp', revision='master')
```

Then run `python model_download.py` in the terminal to start the download. Wait until the model finishes downloading.

> Note: change `cache_dir` to your own model download path.

## Code Preparation

### Python Script

Create a `vllm_model.py` file and put the content below in it. Save the file after you paste the code. The code has detailed comments. If you do not understand a part, open an `issue`.

First, import the `LLM` and `SamplingParams` classes from the `vLLM` library. The `LLM` class is the main class for offline inference with the `vLLM` engine. The `SamplingParams` class sets the sampling parameters. It controls the randomness and diversity of the generated text.

`vLLM` gives you a convenient wrapper. Pass the model name or model path directly. You do not need to initialize the model and tokenizer by hand.

Then use the apply_chat_template function of the tokenizer to format your prompt into the input format the model needs.

By default, Qwen3 enables thinking, like QwQ-32B. This means the model uses its reasoning ability to improve the quality of the answer. For example, when you set enable_thinking=True explicitly in tokenizer.apply_chat_template, or keep the default, the model enters thinking mode.

Use this code example to learn how to use the ` vLLM` engine. The commented parts can extend the model ability, but they are not required. Choose what you need and try it yourself.

```python
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
import json

# When the model is downloaded automatically, use modelscope; otherwise it downloads from HuggingFace
os.environ['VLLM_USE_MODELSCOPE']='True'

def get_completion(prompts, model, tokenizer=None, temperature=0.6, top_p=0.95, top_k=20, min_p=0, max_tokens=4096, max_model_len=8192):
    stop_token_ids = [151645, 151643]
    # Create the sampling parameters. temperature controls the diversity of the generated text. top_p controls the probability of core sampling. top_k controls the quality and diversity of the generated text by limiting the number of candidate words. min_p filters candidate words by setting a probability threshold, which keeps quality and adds diversity
    sampling_params = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, max_tokens=max_tokens, stop_token_ids=stop_token_ids)  # max_tokens limits the maximum output length during inference
    # Initialize the vLLM inference engine
    llm = LLM(model=model, tokenizer=tokenizer, max_model_len=max_model_len,trust_remote_code=True)  # max_model_len limits the sum of the maximum input and output length during inference.
    outputs = llm.generate(prompts, sampling_params)
    return outputs


if __name__ == "__main__":
    # Initialize the vLLM inference engine
    model='/root/autodl-tmp/Qwen/Qwen3-8B' # Set the model path
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False) # Load the tokenizer

    prompt = "给我一个关于大模型的简短介绍。"  # "Give me a short introduction to large models."
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True  # Whether to enable thinking mode. The default is True
    )

    outputs = get_completion(text, model, tokenizer=None, temperature=0.6, top_p = 0.95, top_k=20, min_p=0)  # For thinking mode, the official recommendation is: temperature = 0.6, TopP = 0.95, TopK = 20, MinP = 0.

    # The output is a list of RequestOutput objects that hold the prompt, the generated text, and other information.
    # Print the output.
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, \nResponse: {generated_text!r}")
```

Run the code.

```bash
python vllm_model.py
```

The result is:

```bash
Prompt: '<|im_start|>user\n给我一个关于大模型的简短介绍。<|im_end|>\n<|im_start|>assistant\n',
Response: ' thinking\n好的，用户让我给他一个关于大模型的简短介绍。首先，我需要确定“大模型”指的是什么。通常来说，大模型指的是大规模预训练模型，比如像GPT、BERT这样的深度学习模型。用户可能对AI领域不太熟悉，所以需要解释清楚基本概念。\n\n接下来，我要考虑用户的需求。他们可能是在寻找一个简短的概述，不需要太技术性的术语，但又要涵盖关键点。可能需要包括定义、特点、应用领域以及优势。不过用户要求的是简短，所以不能太冗长。\n\n然后，我需要检查是否有遗漏的重要信息。比如，大模型的规模通常以参数量衡量，比如百亿或千亿参数。此外，它们通常使用Transformer架构，这可能需要提到。另外，应用场景如自然语言处理、图像识别、语音处理等也是重点。\n\n还要注意用户可能的背景。如果是普通用户，可能需要更通俗的解释，避免使用太多专业术语。但如果是技术人员，可能需要更详细的技术细节。不过用户没有说明，所以保持中立，简明扼要。\n\n另外，用户可能想知道大模型的优势，比如强大的泛化能力、多任务处理能力，以及在不同领域的应用实例。同时，可能存在的挑战，比如计算资源需求高、训练成本大，这些是否需要提及？但用户要的是简短介绍，可能不需要深入讨论缺点。\n\n最后，确保语言简洁，结构清晰，分点或分段说明。可能需要用一两句话概括定义，接着说明特点，然后应用领域，最后总结优势。这样用户能快速抓住重点。\n</think>\n\n大模型（Large Language Models, LLMs）是基于深度学习的先进人工智能技术，通过海量文本数据训练，具备强大的语言理解和生成能力。它们通常拥有数十亿至数千亿参数，能够完成文本生成、问答、翻译、编程等复杂任务，广泛应用于智能助手、内容创作、数据分析等领域，显著提升了人机交互的效率与智能化水平。'
```

The response of the model has two parts. One part is the thinking process, wrapped in \ thinking and \</think>. The other part is the final answer, after the \</think> marker.

If you do not need thinking mode, set the ensure_thinking parameter to False. For example:

```python
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
import json

# When the model is downloaded automatically, use modelscope; otherwise it downloads from HuggingFace
os.environ['VLLM_USE_MODELSCOPE']='True'

def get_completion(prompts, model, tokenizer=None, temperature=0.6, top_p=0.95, top_k=20, min_p=0, max_tokens=4096, max_model_len=8192):
    stop_token_ids = [151645, 151643]
    # Create the sampling parameters.
    sampling_params = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, max_tokens=max_tokens, stop_token_ids=stop_token_ids)
    # Initialize the vLLM inference engine
    llm = LLM(model=model, tokenizer=tokenizer, max_model_len=max_model_len,trust_remote_code=True)
    outputs = llm.generate(prompts, sampling_params)
    return outputs


if __name__ == "__main__":
    # Initialize the vLLM inference engine
    model='/root/autodl-tmp/Qwen/Qwen3-8B' # Set the model path
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False) # Load the tokenizer

    prompt = "你是谁？"  # "Who are you?"
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False  # Whether to enable thinking mode. The default is True
    )

    outputs = get_completion(text, model, tokenizer=None, temperature=0.7, top_p = 0.8, top_k=20, min_p=0)  # For non-thinking mode, the official recommendation is: temperature = 0.7, TopP = 0.8, TopK = 20, MinP = 0.

    # The output is a list of RequestOutput objects that hold the prompt, the generated text, and other information.
    # Print the output.
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r},Response: {generated_text!r}")
```

The result is:

```bash
Prompt: '<|im_start|>user\n你是谁？<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n',
Response: '我是通义千问，由通义实验室研发的超大规模语言模型。我能够回答各种问题、创作文字，比如写故事、写邮件、写剧本，还能进行逻辑推理、多语言理解、代码编写等。我旨在成为你最得力的助手，帮助你解决各种问题。有什么我可以帮你的吗？'
```

### Create a server compatible with the OpenAI API

`Qwen3-8B` is compatible with the `OpenAI API` protocol, so you can create an `OpenAI API` server with `vLLM` directly. `vLLM` makes it easy to serve a server that implements the `OpenAI API` protocol. By default, the server starts on http://localhost:8000. The server hosts one model at a time, and it implements the list-models, `completions`, and `chat completions` endpoints.

- `completions`: this is the basic text generation task. The model generates text after a given prompt. This task type is usually used for articles, stories, and emails.
- `chat completions`: this is a dialogue task. The model must understand and generate a dialogue. This task type is usually used for chatbots and dialogue systems.

When you create the server, you can set the model name, model path, chat template, and other parameters.

- The `--host` and `--port` parameters set the address.
- The `--model` parameter sets the model name.
- The `--chat-template` parameter sets the chat template.
- `--served-model-name` sets the name of the served model.
- `--max-model-len` sets the maximum length of the model.
- `--enable-reasoning` enables thinking mode.
- `--reasoning-parser` sets how to parse the reasoning content the model generates. When you set the --enable-reasoning parameter, --reasoning-parser is required. A reasoning model includes an extra reasoning_content field in the output. This field holds the reasoning steps that lead to the final conclusion. A suitable parser extracts and formats this reasoning content correctly. For example, the deepseek_r1 parser fits the DeepSeek R1 series models, and it can parse content in the  thinking ... </think> format.

Copy the command below into the terminal to start the API endpoint of the Qwen3-8 B model.

```bash
VLLM_USE_MODELSCOPE=true vllm serve /root/autodl-tmp/Qwen/Qwen3-8B --served-model-name Qwen3-8B --max_model_len 8192 --enable-reasoning --reasoning-parser deepseek_r1
```

After loading finishes, the message below means the server started.

![Server startup log](/images/qwen3/02-01.webp)

- Check the current model list with the `curl` command.

```bash
curl http://localhost:8000/v1/models
```

The returned value is:

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen3-8B",
      "object": "model",
      "created": 1745950421,
      "owned_by": "vllm",
      "root": "/root/autodl-tmp/Qwen/Qwen3-8B",
      "parent": null,
      "max_model_len": 8192,
      "permission": [
        {
          "id": "modelperm-3f20f566536d445cbfbf5a9ddb115204",
          "object": "model_permission",
          "created": 1745950421,
          "allow_create_engine": false,
          "allow_sampling": true,
          "allow_logprobs": true,
          "allow_search_indices": false,
          "allow_view": true,
          "allow_fine_tuning": false,
          "organization": "*",
          "group": null,
          "is_blocking": false
        }
      ]
    }
  ]
}
```

- Test the `OpenAI Completions API` with the `curl` command.

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen3-8B",
        "prompt": "我想问你，5的阶乘是多少？ thinking\n",
        "max_tokens": 1024,
        "temperature": 0
    }'
```

The returned value is:

```json
{
  "id": "cmpl-fb7fa8e981164942b1e126afe43b2acf",
  "object": "text_completion",
  "created": 1745950506,
  "model": "Qwen3-8B",
  "choices": [
    {
      "index": 0,
      "text": "嗯，好的，我现在要算5的阶乘是多少。首先，我得回忆一下阶乘的定义。阶乘就是从1乘到那个数本身，对吧？比如n的阶乘就是n×(n-1)×(n-2)×…×1。那这样的话，5的阶乘应该是5×4×3×2×1。不过，我是不是应该再仔细确认一下这个定义有没有错误？\n\n让我再想想，比如3的阶乘是3×2×1=6，对吧？那4的阶乘就是4×3×2×1=24，对吗？那5的阶乘应该就是5×4×3×2×1。那这样的话，先算5×4=20，然后20×3=60，接着60×2=120，最后120×1=120。所以结果应该是120？\n\n不过，有没有可能我哪里算错了？比如，是不是有时候阶乘的定义是从0开始？比如0的阶乘是1？不过题目是问5的阶乘，所以应该没问题。那再检查一下每一步的乘法是否正确。\n\n首先，5×4=20，没错。然后20×3=60，对的。接下来60×2=120，没错。最后乘以1的话，结果还是120。所以应该是对的。\n\n或者有没有可能我漏掉了某个步骤？比如，是不是应该包括更多的数？比如，5的阶乘是不是应该包括5×4×3×2×1，而没有其他数？是的，没错。所以结果应该是120。\n\n不过，为了确保万无一失，我可以换一种方式计算。比如，先算4的阶乘是24，然后5的阶乘就是5×24=120。这样是不是更快捷？是的，这样算的话，结果也是一样的。所以两种方法都得到120，应该没错。\n\n或者，我可以使用计算器来验证一下，不过现在假设没有计算器的话，手动计算应该没问题。再试一次：5×4=20，20×3=60，60×2=120，120×1=120。没错，结果一致。\n\n所以，我觉得5的阶乘应该是120。不过，有没有可能我记错了阶乘的定义？比如，是不是有时候阶乘是从0开始的？比如，0! =1，1! =1，2! =2，3! =6，4! =24，5! =120。是的，这样看来是对的。所以答案应该是120。\n\n或者，有没有可能题目中的阶乘有其他定义？比如，某些特殊情况下有不同的定义？不过一般来说，阶乘的标准定义就是n! =n×(n-1)×…×1，所以应该没问题。\n\n总之，经过多次验证，我觉得5的阶乘是120。\n</think>\n\n5的阶乘（记作5!）是通过将从1到5的所有正整数相乘得到的。具体计算过程如下：\n\n$$\n5! = 5 \\times 4 \\times 3 \\times 2 \\times 1\n$$\n\n分步计算：\n1. $5 \\times 4 = 20$\n2. $20 \\times 3 = 60$\n3. $60 \\times 2 = 120$\n4. $120 \\times 1 = 120$\n\n因此，**5的阶乘是120**。\n\n**答案：120**",
      "logprobs": null,
      "finish_reason": "stop",
      "stop_reason": null,
      "prompt_logprobs": null
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "total_tokens": 797,
    "completion_tokens": 785,
    "prompt_tokens_details": null
  }
}
```

- Call the `OpenAI Completions API` with a `Python` script.

```python
# vllm_openai_completions.py
from openai import OpenAI
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="sk-xxx", # Fill in anything. It only passes the endpoint parameter check
)

completion = client.chat.completions.create(
  model="Qwen3-8B",
  messages=[
    {"role": "user", "content": "我想问你，5的阶乘是多少？ thinking\n"}
  ]
)

print(completion.choices[0].message)
```

```shell
python vllm_openai_completions.py
```

The returned value is:

```
ChatCompletionMessage(content='\n\n5的阶乘（记作5!）是将1到5的所有正整数相乘的结果。计算过程如下：\n\n$$\n5! = 5 \\times 4 \\times 3 \\times 2 \\times 1 = 120\n$$\n\n**答案：** 5的阶乘是 **120**。', refusal=None, role='assistant', annotations=None, audio=None, function_call=None, tool_calls=[], reasoning_content='\n嗯，用户问的是5的阶乘是多少。首先，我得确认阶乘的定义。阶乘就是从1乘到那个数，对吧？比如n的阶乘是n×(n-1)×...×1。那5的阶乘就是5×4×3×2×1。\n\n不过，我得仔细检查一下，别搞错了。有时候可能会有计算错误，比如把某个数漏掉或者乘错。比如，5×4是20，然后20×3是60，接着60×2是120，最后120×1还是120。所以结果应该是120。\n\n但用户可能是个刚开始学数学的学生，或者对阶乘不太熟悉，所以需要确认是否理解正确。或者他们可能在做作业，需要快速得到答案。也有可能他们想确认自己计算的正确性，所以给出详细的步骤会更好。\n\n另外，有没有可能用户问的是其他类型的阶乘？比如递归定义或者其他变种？不过一般来说，阶乘都是指标准的n!，所以应该没问题。再想想，有没有可能用户输入有误？比如是不是5的阶乘还是别的数？不过问题明确说是5，所以应该没问题。\n\n再检查一遍计算过程：5×4=20，20×3=60，60×2=120，120×1=120。没错，结果确实是120。所以答案应该是120。不过为了确保万无一失，可以再用另一种方式计算，比如分步计算或者用计算器验证。但作为思考过程，这里已经足够详细了。\n')
```

- Test the `OpenAI Chat Completions API` with the `curl` command.

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen3-8B",
        "messages": [
            {"role": "user", "content": "我想问你，5的阶乘是多少？ thinking\n"}
        ]
    }'
```

The returned value is:

```json
{
  "id": "chatcmpl-ebe5eb4e638449dc83d628175e540365",
  "object": "chat.completion",
  "created": 1745950682,
  "model": "Qwen3-8B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "reasoning_content": "\n嗯，用户问的是5的阶乘是多少。首先，我得确认阶乘的定义。阶乘就是从1乘到那个数，对吧？比如n的阶乘是n×(n-1)×...×1。所以5的阶乘应该是5×4×3×2×1。让我算一下，5乘4是20，然后20乘3是60，接着60乘2是120，最后120乘1还是120。所以答案应该是120。不过，我得再检查一遍，确保没有算错。或者有没有可能用户问的是别的什么？比如有时候可能会有其他数学概念混淆，但阶乘通常就是这个意思。再想想，有没有可能用户输入的时候有错别字？比如“阶乘”是不是别的词？不过看起来没问题。再确认一下计算步骤，5×4=20，没错；20×3=60，对的；60×2=120，没错；120×1=120。没错，应该是对的。或者有没有可能用户需要更详细的解释？比如阶乘的定义或者应用场景？不过问题直接问的是数值，所以直接回答结果应该就可以了。不过有时候用户可能不太清楚阶乘的概念，可能需要简单说明一下。不过根据问题，用户可能已经知道阶乘是什么，只是需要数值。所以直接给出答案120应该没问题。再想想有没有其他可能的错误，比如计算顺序或者乘法错误？比如有没有可能把5×4×3×2×1算成别的？比如5×4=20，20×3=60，60×2=120，120×1=120，没错。或者有没有可能用户问的是5的幂次？比如5的5次方是3125，但那是不同的概念。不过用户明确说是阶乘，所以应该没问题。总之，答案应该是120。\n",
        "content": "\n\n5的阶乘（记作5!）是5×4×3×2×1，计算结果为：\n\n**5! = 5 × 4 × 3 × 2 × 1 = 120**\n\n所以，5的阶乘是 **120**。",
        "tool_calls": []
      },
      "logprobs": null,
      "finish_reason": "stop",
      "stop_reason": null
    }
  ],
  "usage": {
    "prompt_tokens": 20,
    "total_tokens": 511,
    "completion_tokens": 491,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null
}
```

- Call the `OpenAI Chat Completions API` with a `Python` script.

```python
# vllm_openai_chat_completions.py
from openai import OpenAI
openai_api_key = "sk-xxx" # Fill in anything. It only passes the endpoint parameter check
openai_api_base = "http://localhost:8000/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

chat_outputs = client.chat.completions.create(
    model="Qwen3-8B",
    messages=[
        {"role": "user", "content": "什么是深度学习？"},
    ]
)
print(chat_outputs)
```

```shell
python vllm_openai_chat_completions.py
```

The returned value is:

```
ChatCompletion(id='chatcmpl-301a933793e44f1abc01483a52a076a4', choices=[Choice(finish_reason='stop', index=0, logprobs=None, message=ChatCompletionMessage(content='\n\n深度学习（Deep Learning）是**机器学习**的一个子领域，专注于通过模拟人脑神经网络的结构和功能来实现对复杂模式的识别和学习。它的核心思想是使用**多层神经网络**（即“深度”）来自动从数据中提取特征并进行决策，从而解决传统机器学习难以处理的问题。\n\n---\n\n### **核心概念**\n1. **神经网络（Neural Network）**  \n   深度学习的基础是**人工神经网络**（Artificial Neural Network, ANN），它由大量相互连接的节点（神经元）组成，分为输入层、隐藏层和输出层。每一层通过非线性变换将数据从低级特征逐步抽象到高级特征。\n\n2. **深度（Depth）**  \n   “深度”指的是网络中**隐藏层的数量**。传统神经网络可能只有1-2层，而深度学习通常使用**多层（如10层以上）**的网络，从而能捕捉更复杂的模式。\n\n3. **自动特征提取**  \n   与传统机器学习（如SVM、决策树）需要人工设计特征不同，深度学习通过多层网络**自动学习特征**。例如，识别图像中的猫时，网络会自动从像素中学习边缘、纹理、形状等特征，最终识别出猫。\n\n---\n\n### **关键特点**\n- **非线性建模**：通过激活函数（如ReLU、Sigmoid）实现复杂非线性关系的建模。\n- **端到端学习**：从原始数据直接到最终输出，无需人工干预中间步骤。\n- **大规模数据依赖**：需要大量数据训练，但通过数据增强和迁移学习可缓解这一问题。\n- **可解释性差**：模型内部的决策过程难以直观理解（“黑箱”问题）。\n\n---\n\n### **典型应用场景**\n1. **计算机视觉**  \n   - 图像分类（如ResNet、VGG）\n   - 目标检测（如YOLO、Faster R-CNN）\n   - 图像生成（如GAN、StyleGAN）\n\n2. **自然语言处理（NLP）**  \n   - 机器翻译（如Transformer、BERT）\n   - 文本生成（如GPT、T5）\n   - 情感分析\n\n3. **语音识别与合成**  \n   - 语音转文字（如DeepSpeech）\n   - 语音合成（如Tacotron）\n\n4. **推荐系统**  \n   - 基于用户行为数据的个性化推荐（如Netflix、Amazon）\n\n5. **强化学习**  \n   - 游戏AI（如AlphaGo、AlphaStar）\n   - 自动驾驶（如Waymo）\n\n---\n\n### **优势与挑战**\n- **优势**  \n  - 能处理高维、非结构化数据（如图像、文本、语音）。  \n  - 在复杂任务中表现优于传统方法（如人脸识别、医学影像分析）。  \n  - 通过迁移学习可减少对数据量的依赖。\n\n- **挑战**  \n  - 需要大量计算资源（GPU/TPU）和数据。  \n  - 模型训练时间长，调试复杂。  \n  - 可解释性差，可能带来伦理和安全风险（如算法偏见）。\n\n---\n\n### **与传统机器学习的区别**\n| 特性                | 传统机器学习              | 深度学习                  |\n|---------------------|---------------------------|---------------------------|\n| 特征工程            | 需要人工设计特征          | 自动学习特征              |\n| 模型复杂度          | 简单（如SVM、决策树）     | 复杂（多层神经网络）      |\n| 数据需求            | 小规模数据即可            | 需要大量数据              |\n| 可解释性            | 较高                      | 较低（黑箱模型）          |\n| 适用场景            | 结构化数据（如表格）      | 非结构化数据（如图像、文本） |\n\n---\n\n### **总结**\n深度学习通过模拟人脑的神经网络结构，实现了对复杂数据的高效建模和决策。它在图像识别、自然语言处理等领域取得了突破性进展，但也面临计算成本高、可解释性差等挑战。随着技术的发展，深度学习正逐步渗透到更多领域，成为人工智能的核心技术之一。', refusal=None, role='assistant', annotations=None, audio=None, function_call=None, tool_calls=[], reasoning_content='\n嗯，用户问的是“什么是深度学习？”。首先，我需要确定用户对深度学习的了解程度。可能他们刚开始接触这个概念，或者只是听说过但不太清楚具体含义。我应该从基础讲起，但也要保持简洁，避免过于技术化。\n\n首先，深度学习属于机器学习的一个子领域，这点很重要。要解释清楚机器学习和深度学习的关系，可能用户知道机器学习，但不知道深度学习的具体区别。需要提到神经网络，尤其是多层结构，这是深度学习的核心。\n\n然后，可能需要解释为什么叫“深度”，也就是多层网络，这和传统机器学习方法的不同之处。比如，传统方法可能需要手动设计特征，而深度学习自动学习特征，这点可能用户感兴趣，因为自动化的特征提取是深度学习的优势之一。\n\n接下来，应用场景是关键。用户可能想知道深度学习能用来做什么，比如图像识别、自然语言处理、语音识别等。举一些常见的例子，比如人脸识别、推荐系统，这样更具体，容易理解。\n\n还要提到深度学习的优缺点。优点比如处理复杂模式的能力，但缺点可能包括需要大量数据和计算资源，以及模型的可解释性差。用户可能关心实际应用中的挑战，比如数据需求和计算成本。\n\n另外，可能需要区分深度学习和其他机器学习方法，比如支持向量机、决策树等，说明深度学习在处理高维数据和非线性问题上的优势。但也要指出适用场景，不是所有问题都适合用深度学习。\n\n用户可能没有说出来的需求是，他们可能想了解深度学习的现状、发展趋势，或者如何入门。虽然问题只是定义，但可以简要提到这些方面，比如深度学习的广泛应用和当前研究热点，如生成对抗网络、Transformer模型等。\n\n还要注意避免使用太多术语，或者如果使用术语要解释清楚。比如“神经网络”、“激活函数”、“损失函数”等，可能需要简单带过，或者用更通俗的语言描述。\n\n最后，确保回答结构清晰，分点说明，让用户容易理解。可能需要先定义，再讲结构、特点、应用、优缺点，最后总结。这样逻辑清晰，用户能一步步理解。\n'), stop_reason=None)], created=1745950745, model='Qwen3-8B', object='chat.completion', service_tier=None, system_fingerprint=None, usage=CompletionUsage(completion_tokens=1390, prompt_tokens=12, total_tokens=1402, completion_tokens_details=None, prompt_tokens_details=None), prompt_logprobs=None)
```

Also, during all the request handling above, the `API` backend prints the matching logs and statistics:

![API backend logs](/images/qwen3/02-02.webp)
