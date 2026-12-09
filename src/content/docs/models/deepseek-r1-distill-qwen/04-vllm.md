---
title: "DeepSeek-R1-Distill-Qwen-7B vLLM Deployment and Serving"
description: "Serve DeepSeek-R1-Distill-Qwen-7B with vLLM through an OpenAI-compatible API, plus a throughput benchmark."
---

## vLLM introduction

The `vLLM` framework is an efficient **inference and deployment service system** for large language models. It has the following features:

- **Efficient memory management**: Through the `PagedAttention` algorithm, `vLLM` manages the `KV` cache efficiently. It reduces memory waste and improves model runtime efficiency.
- **High throughput**: `vLLM` supports asynchronous processing and continuous batching of requests. It greatly improves model inference throughput and speeds up text generation and processing.
- **Ease of use**: `vLLM` integrates seamlessly with `HuggingFace` models and supports many popular large language models. This simplifies model deployment and inference. It is compatible with the `OpenAI` `API` server.
- **Distributed inference**: The framework supports distributed inference in multi-`GPU` environments. Through model parallelism strategies and efficient data communication, it improves the handling of large models.
- **Open source sharing**: Because `vLLM` is open source, it has active community support. This makes it easy for developers to contribute and improve it, and to push the technology forward together.



## Environment preparation  

The base environment for this article is as follows:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This article assumes that you have already configured the `Pytorch (cuda)` environment above. If not, install it yourself first.

First, switch the `pip` source to speed up downloads and install the dependencies.

```bash
python -m pip install --upgrade pip
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.22.3
pip install openai==1.61.0
pip install tqdm==4.67.1
pip install transformers==4.48.2
pip install vllm==0.7.1
```

> Some learners may hit problems when they set up the environment. On the AutoDL platform we prepared an environment image for DeepSeek-R1-Distill. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/DeepSeek-R1-Distill-self-llm***

## Download the model

Use the `snapshot_download` function from modelscope to download the model. The first argument is the model name. The `cache_dir` argument is the download path for the model.

Create a `model_download.py` file and put the content below in it. Save the file after you paste the code.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', cache_dir='/root/autodl-tmp', revision='master')
```

Then run `python model_download.py` in the terminal to start the download. You need to wait patiently for a while until the model download finishes.

> Note: remember to change `cache_dir` to your model download path.


## **Prepare the code**

### **Python script**

Create a `vllm_model.py` file and put the content below in it. Save the file after you paste the code. The code below has detailed comments. If you do not understand something, please open an `issue`.

First, import the `LLM` and `SamplingParams` classes from the `vLLM` library. The `LLM` class is the main class for running offline inference with the `vLLM` engine. The `SamplingParams` class sets the parameters of the sampling process. It controls and adjusts the randomness and diversity of the generated text.

`vLLM` gives you a very convenient wrapper. You pass the model name or model path directly, and you do not need to initialize the model and tokenizer by hand.

We can use this code example to learn how to use the `vLLM` engine. The commented parts can enrich the model ability, but they are not required. You can choose what you need and try more yourself.

```python
# vllm_model.py
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
import json

# When downloading the model automatically, set modelscope; otherwise it downloads from HuggingFace
os.environ['VLLM_USE_MODELSCOPE']='True'

def get_completion(prompts, model, tokenizer=None, max_tokens=8192, temperature=0.6, top_p=0.95, max_model_len=2048):
    stop_token_ids = [151329, 151336, 151338]
    # Create the sampling parameters. temperature controls the diversity of the generated text, top_p controls the probability of nucleus sampling
    sampling_params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, stop_token_ids=stop_token_ids)
    # Initialize the vLLM inference engine
    llm = LLM(model=model, tokenizer=tokenizer, max_model_len=max_model_len,trust_remote_code=True)
    outputs = llm.generate(prompts, sampling_params)
    return outputs


if __name__ == "__main__":    
    # Initialize the vLLM inference engine
    model='/root/autodl-temp/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B' # Set the model path
    # model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" # Set the model name to download the model automatically
    tokenizer = None
    # Load the tokenizer and pass it to the vLLM model, but this is not required.
    # tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False) 
    
    text = ["请帮我制定个简短的初学者Python学习计划 thinking\n", ] # You can pass multiple prompts at once with a List. According to the DeepSeek official suggestion, each prompt must end with  thinking\n. For math reasoning content, we suggest including (Chinese or English is fine): Please reason step by step, and put your final answer within \boxed{}.

    # messages = [
    #     {"role": "user", "content": prompt+" thinking\n"}
    # ]
    # Messages as a chat template, not required.
    # text = tokenizer.apply_chat_template(
    #     messages,
    #     tokenize=False,
    #     add_generation_prompt=True
    # )

    outputs = get_completion(text, model, tokenizer=tokenizer, max_tokens=8192, temperature=0.6, top_p=0.95, max_model_len=2048) # Thinking needs more output tokens, set max_tokens to 8K. According to the DeepSeek official suggestion, temperature should be 0.5-0.7, and we recommend 0.6

    # The output is a list of RequestOutput objects that hold the prompt, the generated text, and other info.
    # Print the output.
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        if r"</think>" in generated_text:
            think_content, answer_content = generated_text.split(r"</think>")
        else:
            think_content = ""
            answer_content = generated_text
        print(f"Prompt: {prompt!r}, Think: {think_content!r}, Answer: {answer_content!r}")
```
Run the code

```bash
python vllm_model.py
```

The result is as follows:

```bash
Prompt: '请帮我制定个简短的初学者Python学习计划 thinking\n', Think: '好的，我现在要帮用户制定一个简短的初学者Python学习计划。首先，我得考虑用户的使用场景和需求。用户可能是刚接触Python的新手，可能不太熟悉编程的基本概念，所以计划需要既全面又简短。\n\n用户的需求很明确，就是制定一个学习计划，但可能还需要一些指导。所以，我应该提供结构化的建议，分阶段学习，逐步深入，同时加入一些实用的建议，比如练习和资源推荐。\n\n接下来，我得分析用户的可能使用场景。用户可能在赶时间，或者希望有一个系统的学习路径。所以，计划需要高效，每个阶段的时间不宜过长，避免用户感到压力。\n\n然后，我需要考虑用户可能的背景。用户可能没有太多编程经验，所以计划中的内容要从基础开始，逐步引入高级概念。同时，要提醒用户不要急于求成，保持耐心和持续学习。\n\n用户可能的深层需求是希望在有限的时间内快速提升，或者希望通过系统的学习来逐步掌握编程。因此，计划需要涵盖基本概念、编程结构、函数、模块和框架，以及高级内容，确保用户能够全面掌握。\n\n现在，我得把这些思考整合成一个结构化的计划。首先，明确学习目标，然后分阶段安排，包括基础、编程结构、函数、模块和框架，最后是高级内容。每个阶段的建议要具体，比如使用在线资源、练习、阅读书籍等。\n\n另外，我需要提醒用户注意不要急于求成，保持学习的热情和耐心。这样，用户在学习过程中不会感到压力，反而会感到成就感和满足感。\n\n最后，我得确保整个计划简洁明了，每个阶段的时间安排合理，不会让用户感到累重。同时，加入一些实用的建议，如使用在线资源、练习、阅读书籍等，帮助用户更有效地学习。\n\n总结一下，我的计划应该包括以下几个阶段：基础入门、编程结构、函数与模块、框架与高级内容，每个阶段都有具体的学习建议，同时提醒用户保持学习的热情和耐心。\n', Answer: '\n\n以下是一个简短的初学者Python学习计划，分为几个阶段，建议合理安排时间：\n\n---\n\n### **阶段一：Python入门（10天）**\n**目标：** 掌握基本的Python语法和基本编程概念。\n- **学习内容：**\n  - 基本语法：变量、类型、运算符、条件语句、循环（for, while）\n  - 函数：定义、调用、返回值\n  - 列表、元组、集合：基本操作\n  - 字典：基本操作\n  - 代码结构：if语句、try-except块\n- **建议：**\n  - 使用在线资源（Codecademy, LeetCode等）练习\n  - 每天学习1-2小时，完成两到三个练习题\n  - 完成每章课程后进行测试\n\n---\n\n### **阶段二：Python编程（15天）**\n**目标：** 掌握基本编程技巧，学习一些常见的编程问题。\n- **学习内容：**\n  - 逻辑思维：解决简单的问题\n  - 代码结构：函数的嵌套、多线程\n  - 数据结构：数组、字典、集合的高级使用\n  - 交互界面：使用input()和print()函数\n  - 代码优化：使用注释、调试工具\n- **建议：**\n  - 使用在线资源（Codecademy, LeetCode等）解决实际问题\n  - 每天学习1-2小时，完成两到三个练习题\n  - 完成每章课程后进行测试\n\n---\n\n### **阶段三：Python高级内容（10天）**\n**目标：** 掌握Python的高级功能和常用库。\n- **学习内容：**\n  - 梯度下降法、机器学习基础（假设你对机器学习感兴趣）\n  - 解决常见问题：文件处理、图像处理、数据分析\n  - 日期和时间处理：datetime模块\n  - 异常处理：try-except块\n  - 应用编程：解决实际项目\n- **建议：**\n  - 使用在线资源（Codecademy, LeetCode等）解决实际问题\n  - 每天学习1-2小时，完成两到三个练习题\n  - 完成每章课程后进行测试\n\n---\n\n### **阶段四：Python社区与实践（10天）**\n**目标：** 学习Python的社区和实践，提升代码质量和团队协作。\n- **学习内容：**\n  - 代码社区：GitHub、GitHub Pages、Stack Overflow等\n  - 代码风格：使用PEP 8规范\n  - 团队协作：使用GitHub和Git\n  - 项目实践：完成一个完整的项目\n- **建议：**\n  - 使用在线资源（Codecademy, LeetCode等）解决实际问题\n  - 每天学习1-2小时，完成两到三个练习题\n  - 完成每章课程后进行测试\n\n---\n\n### **结束建议：**\n- **保持耐心：** Python学习需要时间和积累，不要急于求成\n- **持续学习：** 每天花1-2小时学习，保持学习的热情\n- **记录学习进展：** 定期记录学习内容和成果，逐步完善计划\n\n希望这个计划能帮助你快速掌握Python！如果还有其他问题，随时提问！'
```

![vLLM script output showing the model plan](/images/deepseek-r1-distill-qwen/04-1.webp)



### Create a server compatible with the OpenAI API interface

`DeepSeek-R1-Distill-Qwen` is compatible with the `OpenAI API` protocol, so we can create an `OpenAI API` server directly with `vLLM`. `vLLM` makes it very easy to deploy a server that implements the `OpenAI API` protocol. By default, it starts the server at http://localhost:8000. The server hosts one model at a time and implements the list models, `completions`, and `chat completions` endpoints.

- `completions`: This is the basic text generation task. The model generates a piece of text after a given prompt. This task type is usually used to generate articles, stories, emails, and so on.
- `chat completions`: This is a dialogue-oriented task. The model needs to understand and generate dialogue. This task type is usually used to build chatbots or dialogue systems.

When we create the server, we can set parameters such as the model name, the model path, and the chat template.

- The `--host` and `--port` parameters set the address.
- The `--model` parameter sets the model name.
- The `--chat-template` parameter sets the chat template.
- `--served-model-name` sets the name of the served model.
- `--max-model-len` sets the max length of the model.

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /root/autodl-tmp/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
  --served-model-name DeepSeek-R1-Distill-Qwen-7B \
  --max-model-len=2048
```

After loading finishes, the message below means the service started successfully.

![vLLM OpenAI API server started successfully](/images/deepseek-r1-distill-qwen/04-2.webp)

- Use the `curl` command to view the current model list

```bash
curl http://localhost:8000/v1/models
```

​	The return value looks like this

```json
{
    "object": "list",
    "data": [
        {
            "id": "DeepSeek-R1-Distill-Qwen-7B",
            "object": "model",
            "created": 1738591538,
            "owned_by": "vllm",
            "root": "/root/autodl-tmp/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            "parent": null,
            "max_model_len": 2048,
            "permission": [
                {
                    "id": "modelperm-05ee4d8c73c44ca890ab982f3b43de88",
                    "object": "model_permission",
                    "created": 1738591538,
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

- Use the `curl` command to test the `OpenAI Completions API`


```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "DeepSeek-R1-Distill-Qwen-7B",
        "prompt": "我想问你，5的阶乘是多少？ thinking\n",
        "max_tokens": 1024,
        "temperature": 0
    }'
```

​	The return value looks like this

```json
{
    "id": "cmpl-aaa8af926770477ab42c2ab865cdc5da",
    "object": "text_completion",
    "created": 1738592033,
    "model": "DeepSeek-R1-Distill-Qwen-7B",
    "choices": [
        {
            "index": 0,
            "text": "首先，5的阶乘是指从1乘到5的乘积。\n\n计算步骤如下：\n\n1. 5 × 4 = 20\n2. 20 × 3 = 60\n3. 60 × 2 = 120\n4. 120 × 1 = 120\n\n因此，5的阶乘等于120。\n</think>\n\n**解答：**\n\n5的阶乘（写作 \\(5!\\)) 表示从1乘到5的乘积。计算如下：\n\n\\[\n5! = 5 \\times 4 \\times 3 \\times 2 \\times 1 = 120\n\\]\n\n**最终答案：**\n\n\\[\n\\boxed{120}\n\\]",
            "logprobs": null,
            "finish_reason": "stop",
            "stop_reason": null,
            "prompt_logprobs": null
        }
    ],
    "usage": {
        "prompt_tokens": 13,
        "total_tokens": 177,
        "completion_tokens": 164,
        "prompt_tokens_details": null
    }
}
```

- Use a `Python` script to send a request to the `OpenAI Completions API`


```python
# vllm_openai_completions.py
from openai import OpenAI
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="sk-xxx", # Fill in anything. It only passes the interface parameter check
)

completion = client.chat.completions.create(
  model="DeepSeek-R1-Distill-Qwen-7B",
  messages=[
    {"role": "user", "content": "我想问你，5的阶乘是多少？ thinking\n"}
  ]
)

print(completion.choices[0].message)
```

```shell
python vllm_openai_completions.py
```

​	The return value looks like this

```
ChatCompletionMessage(content='首先，5的阶乘是指从1乘到5的乘积。\n\n计算步骤如下：\n\n1. 5 × 4 = 20\n2. 20 × 3 = 60\n3. 60 × 2 = 120\n4. 120 × 1 = 120\n\n因此，5的阶乘等于120。\n</think>\n\n**解答：**\n\n5的阶乘（写作 \\(5!\\)) 表示从1乘到5的乘积。计算如下：\n\n\\[\n5! = 5 \\times 4 \\times 3 \\times 2 \\times 1 = 120\n\\]\n\n**最终答案：**\n\n\\[\n\\boxed{120}\n\\]', refusal=None, role='assistant', function_call=None, tool_calls=[])
```

- Use the `curl` command to test the `OpenAI Chat Completions API`


```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "DeepSeek-R1-Distill-Qwen-7B",
        "messages": [
            {"role": "user", "content": "我想问你，5的阶乘是多少？ thinking\n"}
        ]
    }'
```

The return value looks like this

```json
{
    "id": "chatcmpl-2942afba07544b5dbaad4e245671770d",
    "object": "chat.completion",
    "created": 1738592210,
    "model": "DeepSeek-R1-Distill-Qwen-7B",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "reasoning_content": null,
                "content": "\n\n5的阶乘（factorial）是计算在5的前面接数的连乘积。具体计算如下：\n\n5! = 5 × 4 × 3 × 2 × 1 = 120",
                "tool_calls": []
            },
            "logprobs": null,
            "finish_reason": "stop",
            "stop_reason": null
        }
    ],
    "usage": {
        "prompt_tokens": 15,
        "total_tokens": 64,
        "completion_tokens": 49,
        "prompt_tokens_details": null
    },
    "prompt_logprobs": null
}
```

- Use a `Python` script to send a request to the `OpenAI Chat Completions API`


```python
# vllm_openai_chat_completions.py
from openai import OpenAI
openai_api_key = "sk-xxx" # Fill in anything. It only passes the interface parameter check
openai_api_base = "http://localhost:8000/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

chat_outputs = client.chat.completions.create(
    model="DeepSeek-R1-Distill-Qwen-7B",
    messages=[
        {"role": "user", "content": "什么是深度学习？"},
    ]
)
print(chat_outputs)
```

```shell
python vllm_openai_chat_completions.py
```

The return value looks like this

```
ChatCompletion(id='chatcmpl-34386ff2bc8145d0af8f8245fa792197', choices=[Choice(finish_reason='stop', index=0, logprobs=None, message=ChatCompletionMessage(content=' thinking\n深度学习是一种通过多层神经网络来解决复杂问题的技术。它不仅利用传统机器学习的方法，还引入了大量计算机科学和神经科学的知识。深度学习算法利用大量数据来进行学习，能够自动提取复杂的特征或解决非线性问题。在图像识别、语音识别、情感分析等任务中，深度学习算法的表现尤为突出。虽然深度学习算法的准确性来源于大量训练数据，但这也意味着训练数据的质量和规模是一个关键的技术挑战。在相反的情况下，过拟合和过学习可能会影响模型的表现。\n\n深度学习经历了从基层到高层的 Architectual evolution。从基本的单层感知机到复杂的高级模型，如卷积神经网络（CNN）、循环神经网络（RNN）、长短期记忆网络（LSTM）、这些结构如何帮助模型更好地理解和处理数据，是深度学习中非常重要的环节。\n\n最后，在实际应用中，需要考虑各种策略，比如数据和算法的兼容性，模型的可解释性等，以确保深度学习模型在实际应用中的有效性。此外，持续优化和改进模型即使在面临挑战的情况下，也是深度学习领域的重要工作。\n</think>\n\n深度学习是基于神经网络通过多层的递归结构来解决复杂问题的技术。它通过修改神经网络的结构和并结合多种优化算法来学习和抽取多种特征信息，使其能够在任何工业和科学研究中表现优异，尤其是在 attach图像识别、语音识别、情感分析等千年难破的难题上表现出色。\n\n深度学习能够自动学习和发现数据中的特征，不需要人工干预。通过海量的数据进行训练，深度学习模型能够自动提取复杂的特征，并利用这些特征解决难以用传统方法直接解决的问题。\n\n深度学习的核心在于算法的复杂性，这些算法能够识别和理解细节中的潜在关系，同时考虑到数据中的非线性交互作用。这种非线性性让深度学习能够处理复杂接近真实的数据分布，并在面对记忆不清晰或者复杂数据时表现出突出的表现。\n\n例如，在语音识别中，深度学习模型能够识别 nuanced的语音特征，而不仅仅是简单的转过的语音或大老景的nr frhotmail。同样，在图像识别中，深度学习能够捕捉到复杂的纹理和颜色变化，使其识别更精细的细节。\n\n总结而言，深度学习通过构建复杂的神经网络结构，结合先进的训练方法，可以自动提取数据中的有效特征，从而解决非线性问题，同时在低真实通用性能成本下展现出目前最好的水平。', refusal=None, role='assistant', audio=None, function_call=None, tool_calls=[], reasoning_content=None), stop_reason=None)], created=1738592410, model='DeepSeek-R1-Distill-Qwen-7B', object='chat.completion', service_tier=None, system_fingerprint=None, usage=CompletionUsage(completion_tokens=511, prompt_tokens=7, total_tokens=518, completion_tokens_details=None, prompt_tokens_details=None), prompt_logprobs=None)
```

Also, in all the request handling above, the `API` backend prints the corresponding logs and statistics 😊
![vLLM backend logs and statistics](/images/deepseek-r1-distill-qwen/04-3.webp)



## Inference speed test

Since `vLLM` is an efficient inference and deployment service system for large language models, let us test the reply generation speed of the model. Let us see how much faster it is than the original speed. Here we use the `benchmark_throughput.py` script that comes with `vLLM`. You can put the `benchmark_throughput.py` script in the current folder under the `/root/autodl-tmp/` directory. You can also [download the latest script](https://github.com/vllm-project/vllm/blob/main/benchmarks/benchmark_throughput.py) yourself.

Below are some parameter descriptions for the `benchmark_throughput.py` script:

- The `--model` parameter sets the model path or name.
- `--backend` is the inference backend. It can be `vllm`, `hf`, or `mii`. They correspond to the `vLLM`, `HuggingFace`, and `Mii` inference backends.
- `--input-len` input length
- `--output-len` output length
- `--num-prompts` number of prompts to generate
- `--seed` random seed
- `--dtype` data type
- `--max-model-len` model max length
- `--hf_max_batch_size` the max batch size of the `transformers` library (it is only valid for the `hf` inference backend and is a required field)
- `--dataset` dataset path. (If not set, data is generated automatically)



The command and parameter settings to test the `vLLM` inference speed

```bash
python benchmark_throughput.py \
	--model /root/autodl-tmp/qwen/DeepSeek-R1-Distill-Qwen-7B \
	--backend vllm \
	--input-len 64 \
	--output-len 128 \
	--num-prompts 25 \
	--seed 2025 \
  --dtype float16 \
  --max-model-len 512
```

The result is as follows

```
Throughput: 29.34 requests/s, 5632.68 total tokens/s, 3755.12 output tokens/s
```
