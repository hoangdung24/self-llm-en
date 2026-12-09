---
title: "GLM-4-9B-chat vLLM Deployment and Serving"
description: "Deploy GLM-4-9B-chat with vLLM, expose an OpenAI-compatible API, and benchmark throughput."
---

## **vLLM Introduction**

The vLLM framework is an efficient **inference and deployment serving system** for large language models (LLMs). It has these features:

- **Efficient memory management**: through the PagedAttention algorithm, vLLM manages the KV cache efficiently. It reduces wasted memory and improves model runtime efficiency.
- **High throughput**: vLLM supports async processing and continuous request batching. This greatly improves model inference throughput and speeds up text generation and processing.
- **Ease of use**: vLLM integrates seamlessly with HuggingFace models and supports many popular large language models. This simplifies model deployment and inference. It is compatible with the OpenAI API server.
- **Distributed inference**: the framework supports distributed inference in multi-GPU environments. Through model parallelism and efficient data communication, it improves the ability to handle large models.
- **Open source**: vLLM is open source and has active community support. Developers can contribute and improve it, and push the technology forward together.

## **Environment Setup**

On the Autodl platform, rent a machine with a 3090 or similar GPU that has 24 GB of video memory. Select the image PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1 as shown below.

Next, open the JupyterLab of the server you just rented. Open a terminal inside it to configure the environment, download the model, and run the demo.

![AutoDL image selection showing PyTorch 2.1.0, Python 3.10, and CUDA 12.1](/images/glm-4/image04-1.webp)

Change the pip source to speed up the download, and install the dependencies.

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.11.0
pip install openai==1.17.1
pip install torch==2.1.2+cu121
pip install tqdm==4.64.1
pip install transformers==4.39.3
# Download flash-attn, wait about 10 minutes~
MAX_JOBS=8 pip install flash-attn --no-build-isolation
pip install vllm==0.4.0.post1
```

Installing vLLM directly installs the CUDA 12.1 version.

```bash
pip install vllm
```

If you need to install vLLM in a CUDA 11.8 environment, use the command below. Specify the vLLM version and the python version to download.

```bash
export VLLM_VERSION=0.4.0
export PYTHON_VERSION=38
pip install https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu118-cp${PYTHON_VERSION}-cp${PYTHON_VERSION}-manylinux1_x86_64.whl --extra-index-url https://download.pytorch.org/whl/cu118
```

> Some users may hit problems while configuring the environment. We prepared a vLLM environment image on the AutoDL platform. This image fits any deployment environment that needs vLLM. Click the link below to create an AutoDL example directly. vLLM requires a high torch version. A higher version supports more models and gives better results, so we build a fresh image. **https://www.codewithgpu.com/i/datawhalechina/self-llm/GLM-4**

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path for the model.

Create a model_download.py file under /root/autodl-tmp and put the content below in it. Save the file right after you paste the code, as shown below. Then run `python /root/autodl-tmp/model_download.py` to start the download. The model size is 14 GB, and the download takes about 2 minutes.

```bash
import torch 
from modelscope import snapshot_download, AutoModel, AutoTokenizer
osmodel_dir = snapshot_download('ZhipuAI/glm-4-9b-chat', cache_dir='/root/autodl-tmp', revision='master')
```

## **Code Preparation**

### **Python File**

Create a vllm_model.py file under /root/autodl-tmp and put the content below in it. Save the file right after you paste the code. The code below has detailed comments. If something is not clear, open an issue.

First import the LLM and SamplingParams classes from the vLLM library. The `LLM` class is the main class for running offline inference with the vLLM engine. The `SamplingParams` class sets the parameters of the sampling process. It controls and adjusts the randomness and diversity of the generated text.

vLLM offers a very convenient wrapper. We can pass the model name or model path directly. We do not need to initialize the model and tokenizer by hand.

We can use this demo to get familiar with the vLLM engine. The commented-out parts can enrich the model ability, but they are not required. You can choose as needed.

```python
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import os
import json

# When auto-downloading the model, specify modelscope. If not set, it downloads from huggingface
# os.environ['VLLM_USE_MODELSCOPE']='True'

def get_completion(prompts, model, tokenizer=None, max_tokens=512, temperature=0.8, top_p=0.95, max_model_len=2048):
    stop_token_ids = [151329, 151336, 151338]
    # Create sampling params. temperature controls the diversity of the generated text, top_p controls the probability of nucleus sampling
    sampling_params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, stop_token_ids=stop_token_ids)
    # Initialize the vLLM inference engine
    llm = LLM(model=model, tokenizer=tokenizer, max_model_len=max_model_len,trust_remote_code=True)
    outputs = llm.generate(prompts, sampling_params)
    return outputs


if __name__ == "__main__":    
    # Initialize the vLLM inference engine
    model='/root/autodl-tmp/ZhipuAI/glm-4-9b-chat' # Specify the model path
    # model="THUDM/glm-4-9b-chat" # Specify the model name and auto-download the model
    tokenizer = None
    # tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False) # Load the tokenizer and pass it to the vLLM model, but this is not required.
    
    text = ["给我介绍一下大型语言模型。",
           "告诉我如何变强。"]
    # messages = [
    #     {"role": "system", "content": "你是一个有用的助手。"},
    #     {"role": "user", "content": prompt}
    # ]
    # Messages as a chat template, not required.
    # text = tokenizer.apply_chat_template(
    #     messages,
    #     tokenize=False,
    #     add_generation_prompt=True
    # )

    outputs = get_completion(text, model, tokenizer=tokenizer, max_tokens=512, temperature=1, top_p=1, max_model_len=2048)

    # The output is a list of RequestOutput objects that hold the prompt, generated text, and other info.
    # Print the output.
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```
The result is shown below:
```bash
Prompt: '给我介绍一下大型语言模型。', Generated text: '大型语言模型是一种基于深度学习的自然语言处理技术，它能够理解、生成和翻译自然语言，为用户提供丰富的语言交互体验。\n\n以下是关于大型语言模型的一些关键信息：\n\n### 1. 设计目标\n\n- **理解自然语言**：能够理解用户的意图和需求，并进行相应的响应。\n- **生成自然语言**：根据输入生成符合语法和语义的自然语言回答。\n- **翻译自然语言**：在多种语言之间进行流畅的翻译。\n\n### 2. 技术架构\n\n- **深度学习**：采用神经网络技术对大量文本数据进行训练，以实现模型的理解、生成和翻译能力。\n- **预训练**：通过在大量无标注数据上进行预训练，使模型具备初步的语言理解和生成能力。\n- **微调**：在特定任务上进行微调，进一步提升模型在该任务上的表现。\n\n### 3. 应用场景\n\n- **问答系统**：如搜索引擎、智能客服、知识问答等。\n- **文本生成**：如内容创作、摘要生成、对话生成等。\n- **机器翻译**：在跨语言交流、全球电商等领域有广泛应用。\n\n### 4. 发展趋势\n\n- **模型规模不断扩大**：随着计算力的提升，模型规模将逐渐增大，性能也将相应提升。\n- **多模态融合**：将自然语言处理与图像、语音等其他模态信息融合，实现更全面的交互体验。\n- **可解释性和公平性**：关注模型的可解释性和公平性，提高用户对模型的信任。\n\n大型语言模型在改善人机交互、促进信息传播等方面具有重要作用。\n\n大型语言模型（Large Language Models，LLMs）是一种基于深度学习的自然语言处理（Natural Language Processing，NLP）技术，其核心能力在于理解和生成自然语言。以下是一些关于大型语言模型的关键点：\n\n1. **模型规模**：大型语言模型的规模巨大，通常包含数十亿至数千亿个参数。例如，GPT-3拥有1750亿个参数，是迄今为止最大的语言模型。\n\n2. **训练数据**：这些模型通常在大量文本数据上进行训练，包括书籍、新闻、网页等。这些数据帮助模型学习语言的高级特性，比如语法、语义和风格。\n\n3. **生成能力**：大型语言模型能够根据给定文本或上下文自主生成连贯、富有逻辑性的文本。这种能力在文本生成、摘要、机器翻译等领域有广泛的应用。\n\n4. **适应能力**：尽管这些模型能够生成'


Prompt: '告诉我如何变强。', Generated text: '\n变强是一个全面的提升过程，它包括身体、心理和精神的各个方面。以下是一些建议，希望能帮助你实现变强的目标：\n\n1. **身体强化**：\n   - **规律锻炼**：制定一个合理的训练计划，包括有氧运动（如跑步、游泳）和重量训练，可以提高身体的耐力和力量。\n   - **营养饮食**：健康饮食对身体的恢复和生长至关重要。保证摄入足够的蛋白质、碳水化合物、脂肪和微量元素。\n   - **充足睡眠**：保证每晚7-9小时的高质量睡眠，有助于身体恢复和内分泌平衡。\n\n2. **心理调适**：\n   - **正面思考**：保持积极的心态，面对挑战时，适时调整自己的心态，避免消极情绪的影响。\n   - **抗压能力**：培养面对挫折和压力的能力，可以通过冥想、瑜伽等方式来增强情绪管理能力。\n\n3. **精神成长**：\n   - **持续学习**：通过阅读、上课、参加讨论等方式，不断丰富自己的知识和视野。\n   - **目标设定**：明确自己的长期和短期目标，并制定实现这些目标的计划。\n\n具体措施如下：\n\n- **制定计划**：根据自身情况制定详细的计划，如每周锻炼几次，每次锻炼多长时间等。\n- **跟踪进度**：记录自己的训练和饮食，定期进行自我评估，调整计划。\n- **寻求帮助**：如果条件允许，可以聘请专业教练进行指导。\n- **保持耐心**：变强是一个长期的过程，需要耐心和毅力。\n\n请根据自己的实际情况，有选择性地采纳这些建议，不断努力，你会越来越强的。加油！🌟💪✊🏼🏃\u200d♀️🏃\u200d♂️👊\u200d♀️👊\u200d♂️🏋️\u200d♀️🏋️\u200d♂️🥗🍎💤📚💼🥼🧘\u200d♀️🧘\u200d♂️🎯🎯🎯。🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉'
```

### **Create an OpenAI API-compatible Server**

GLM4 is compatible with the OpenAI API protocol, so we can create an OpenAI API server directly with vLLM. vLLM makes it very easy to serve an OpenAI API protocol server. By default it starts the server on <u>http://localhost:8000</u>. The server hosts one model at a time and implements the list models, completions, and chat completions endpoints.

- completions: a basic text generation task. The model generates a piece of text after a given prompt. This task type is often used to generate articles, stories, and emails.
- chat completions: a dialogue-oriented task. The model needs to understand and generate dialogue. This task type is often used to build chatbots or dialogue systems.

When you create the server, you can set parameters such as the model name, model path, and chat template.

- The --host and --port parameters set the address.
- The --model parameter sets the model name.
- The --chat-template parameter sets the chat template.
- --served-model-name sets the name of the served model.
- --max-model-len sets the max length of the model.

We set `--max-model-len=2048` here because the max length of the GLM4-9b-Chat model is too long at 128K. This makes vLLM use too many resources when it initializes the KV cache.

```bash
python -m vllm.entrypoints.openai.api_server --model /root/autodl-tmp/ZhipuAI/glm-4-9b-chat  --served-model-name glm-4-9b-chat --max-model-len=2048 --trust-remote-code
```

1. Use the curl command to view the current model list.

```bash
curl http://localhost:8000/v1/models
```

The returned value is shown below:

```bash
{"object":"list","data":[{"id":"glm-4-9b-chat","object":"model","created":1717567231,"owned_by":"vllm","root":"glm-4-9b-chat","parent":null,"permission":[{"id":"modelperm-4fdf01c1999f4df1a0fe8ef96fd07c2f","object":"model_permission","created":1717567231,"allow_create_engine":false,"allow_sampling":true,"allow_logprobs":true,"allow_search_indices":false,"allow_view":true,"allow_fine_tuning":false,"organization":"*","group":null,"is_blocking":false}]}]}
```

1. Use the curl command to test the OpenAI Completions API.

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
            "model": "glm-4-9b-chat",
            "prompt": "你好",        
            "max_tokens": 7,        
            "temperature": 0    
         }'
```

The returned value is shown below:

```bash
{"id":"cmpl-8bba2df7cfa1400da705c58946389cc1","object":"text_completion","created":1717568865,"model":"glm-4-9b-chat","choices":[{"index":0,"text":"，请问有什么可以帮助您的？您好","logprobs":null,"finish_reason":"length","stop_reason":null}],"usage":{"prompt_tokens":3,"total_tokens":10,"completion_tokens":7}}
```

You can also call the OpenAI Completions API with a python script. Here we set the extra parameter `extra_body` and pass in the stop word ids from `stop_token_ids`. When the openai api cannot meet your needs, you can add them the way the official vllm docs show. https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html

```python
from openai import OpenAI
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="token-abc123", # Set it to anything, it only passes the interface parameter check
)

completion = client.chat.completions.create(
  model="glm-4-9b-chat",
  messages=[
    {"role": "user", "content": "你好"}
  ],
  # Set extra parameters
  extra_body={
    "stop_token_ids": [151329, 151336, 151338]
  }
)

print(completion.choices[0].message)
```

The returned value is shown below:

```bash
ChatCompletionMessage(content='\n你好👋！很高兴见到你，有什么可以帮助你的吗？', role='assistant', function_call=None, tool_calls=None)
```

1. Use the curl command to test the OpenAI Chat Completions API.

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{        
            "model": "glm-4-9b-chat",
            "messages": [            
                  {"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": "你好"}
            ],
            "max_tokens": 7,        
            "temperature": 0 
            
         }'
```

The returned value is shown below:

```bash
{"id":"cmpl-8b02ae787c7747ecaf1fb6f72144b798","object":"chat.completion","created":1717569334,"model":"glm-4-9b-chat","choices":[{"index":0,"message":{"role":"assistant","content":"\n你好👋！很高兴"},"logprobs":null,"finish_reason":"length","stop_reason":null}],"usage":{"prompt_tokens":16,"total_tokens":23,"completion_tokens":7}
```

You can also call the OpenAI Chat Completions API with a python script.

```python
from openai import OpenAIopenai_api_key = "EMPTY" # Set it to anything, it only passes the interface parameter checkopenai_api_base = "http://localhost:8000/v1"client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

chat_outputs = client.chat.completions.create(
    model="glm-4-9b-chat",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你好"},
    ],
      # Set extra parameters
      extra_body={
        "stop_token_ids": [151329, 151336, 151338]
  }
)
print(chat_outputs)
```

The returned value is shown below:

```bash
ChatCompletion(id='cmpl-16b1c36dc695426cacee23b79d179d52', choices=[Choice(finish_reason='stop', index=0, logprobs=None, message=ChatCompletionMessage(content='\n你好👋！有什么可以帮助你的吗？', role='assistant', function_call=None, tool_calls=None), stop_reason=151336)], created=1717569519, model='glm-4-9b-chat', object='chat.completion', system_fingerprint=None, usage=CompletionUsage(completion_tokens=12, prompt_tokens=16, total_tokens=28))
```

The API backend also prints some logs and statistics while it handles requests.

## **Speed Test**

Since vLLM is claimed to be an efficient large language model inference and deployment serving system, let us test the generation speed of the model. See how large the gap is compared with the original speed. Here we use the benchmark_throughput.py script that ships with vLLM. Copy the benchmark_throughput.py script from the current folder to /root/autodl-tmp/, or download the script yourself.

Below are some parameter notes for the benchmark_throughput.py script:

- The --model parameter sets the model path or name.
- --backend is the inference backend. It can be vllm, hf, or mii. They map to the vLLM, HuggingFace, and Mii inference backends.
- --input-len input length
- --output-len output length
- --num-prompts number of prompts to generate
- --seed 2024 random seed
- --dtype float16 float precision
- --max-model-len model max length
- --hf_max_batch_size max batch size of the transformers library (only valid for the hf inference backend, and required)
- --dataset dataset path. (Auto-generated data if not set)

Test the vLLM speed:

```bash
python benchmark_throughput.py \
        --model /root/autodl-tmp/ZhipuAI/glm-4-9b-chat \
        --backend vllm \
        --input-len 64 \
        --output-len 128 \
        --num-prompts 25 \
        --seed 2024 \
    --dtype float16 \
    --max-model-len 512 \
    --trust-remote-code
```

The result is shown below:

```
Throughput: 7.41 requests/s, 1423.36 tokens/s
```

Test the original way (using the huggingface transformers library):

```bash
python benchmark_throughput.py \
        --model /root/autodl-tmp/ZhipuAI/glm-4-9b-chat \
        --backend hf \
        --input-len 64 \
        --output-len 128 \
        --num-prompts 25 \
        --seed 2024 \
        --dtype float16 \
    --hf-max-batch-size 25 \
    --trust-remote-code
```

The result is shown below:

```
Throughput: 3.40 requests/s, 652.15 tokens/s
```

Comparing the two speeds, in this test vLLM is more than **100%** faster than the original speed (this test is fairly casual, it is only a reference for this case, and it has no reference value for other cases).

| Inference framework | Throughput | tokens/s |
| :---: | :---: | :---: |
| vllm | 7.41 requests/s | 1423.36 tokens/s |
| hf | 3.40 requests/s | 652.15 tokens/s |
| diff | 117.94% | 118.26% |
