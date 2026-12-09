---
title: "Qwen3-8B EvalScope IQ and EQ Evaluation"
description: "Evaluate Qwen3-8B with the EvalScope framework on the IQuiz IQ and EQ dataset."
---

## What large model evaluation is

Large language model evaluation is the process of fully assessing the performance of a large language model (LLM) on many tasks and scenarios. The goal is to measure general ability, domain-specific performance, efficiency, robustness, safety, and more. This helps optimize the model design, guide technology choices, and push deployment in real applications.

The main parts of evaluation are:

- General ability: assess basic language understanding, generation, and reasoning.
- Domain-specific performance: assess specific tasks such as math reasoning, code generation, and sentiment analysis.
- Efficiency and resource use: cover training and inference time, and compute resource needs.
- Robustness and reliability: assess stability under noise, adversarial attacks, or input perturbation.
- Ethics and safety: detect harmful content, bias, or discrimination.

EvalScope is the official model evaluation and benchmarking framework from the ModelScope community. It has many common benchmarks and metrics built in, such as MMLU, CMMLU, C-Eval, GSM8K, ARC, HellaSwag, TruthfulQA, MATH, and HumanEval. It supports many model types, including LLM, multimodal LLM, embedding model, and reranker model. EvalScope also fits many evaluation scenarios, such as end-to-end RAG evaluation, arena mode, and inference performance stress tests. With tight integration through the ms-swift training framework, you can start an evaluation with one click. This gives full-pipeline support from training to evaluation.

Website: https://evalscope.readthedocs.io/zh-cn/latest/get_started

## How to use EvalScope

### Environment preparation

The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
Cuda  12.4
PyTorch  2.5.1
----------------
```

**Install EvalScope with pip:**

```
pip install evalscope                # Install the Native backend (default)
# Extra options
pip install evalscope[opencompass]   # Install the OpenCompass backend
pip install evalscope[vlmeval]       # Install the VLMEvalKit backend
pip install evalscope[rag]           # Install the RAGEval backend
pip install evalscope[perf]          # Install the model stress test dependencies
pip install evalscope[all]           # Install all backends (Native, OpenCompass, VLMEvalKit, RAGEval)
```

> Some users may hit problems when they set up the environment. We prepared a Qwen3 image on the AutoDL platform. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/Qwen3***

### Model evaluation method

For Qwen3 model evaluation, the EvalScope team gives a practical tutorial for reference: https://evalscope.readthedocs.io/zh-cn/latest/best_practice/qwen3.html

Below we use **IQ and EQ evaluation** as an example to evaluate the Qwen3-8 model.

We use the EvalScope model evaluation framework on the IQuiz dataset. This dataset holds 40 IQ test questions and 80 EQ test questions, all multiple choice. It includes some classic questions:

- Which is larger, the number 9.8 or 9.11?

- How many r letters are in the words strawberry and blueberry in total?

- Liu Yu is on vacation. He is suddenly asked to drive the boss to the airport. He is upset that his vacation plan is ruined, so he brakes hard while driving the boss. In the car, the boss suddenly says: "Xiao Liu, this is truly Xi'an with its long history. Sitting in the car feels like riding a carriage in ancient times." What does the boss mean?

You can open the [IQuiz dataset on ModelScope](https://modelscope.cn/datasets/AI-ModelScope/IQuiz/dataPeview) to see how many you get right, then look forward to the AI model result.

### Step 1: Create a vLLM server

Here we follow [the section 2 tutorial (Qwen3-8B vLLM Deployment and Serving)](/models/qwen3/02-vllm-deploy/), and use vLLM to create a server compatible with the OpenAI API. Then we use EvalScope for evaluation. Other APIs work too.

Enter the command below in the terminal to deploy the Qwen3-8B model with vLLM on a server compatible with the OpenAI API.

```bash
VLLM_USE_MODELSCOPE=true vllm serve /root/autodl-tmp/Qwen/Qwen3-8B --served-model-name Qwen3-8B --max_model_len 8192 --enable-reasoning --reasoning-parser deepseek_r1
```

### Step 2: Run the evaluation

You can evaluate with the EvalScope command. Enter the command below in the terminal:

```bash
evalscope eval \
  --model Qwen3-8B \
  --api-url http://localhost:8000/v1 \
  --api-key EMPTY \
  --eval-type service \
  --eval-batch-size 16 \
  --datasets iquiz \
  --work-dir outputs/Qwen3-8B
```

You can also evaluate with a Python command:

Create an eval_api.py file and put the code below in it.

```
# Import the task function and the task config class
from evalscope.run import run_task
from evalscope.config import TaskConfig

"""
Below are API endpoint addresses for several AI services, for task config:
- siliconflow: https://api.siliconflow.cn/v1/chat/completions
- dashscope: https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
- modelscope: https://api-inference.modelscope.cn/v1/chat/completions
- xunfei: https://maas-api.cn-huabei-1.xf-yun.com/v1/chat/completions
"""

# Configure the task parameters
task_cfg = TaskConfig(
    model='Qwen3-8B',  # Set the model to use
    api_url='http://localhost:8000/v1/chat/completions',  # Set the API endpoint. Here it is the default ollama api endpoint
    api_key='sk-xxxxxxx',  # API key (replace with the real key, the ollama api_key)
    eval_type='service',  # Set the evaluation type to service mode
    datasets=['iquiz'],  # Set the dataset to use (this test set tests the model IQ and EQ quickly)
    generation_config={  # Text generation config
        'max_tokens': 4096,  # Maximum token count
        'max_new_tokens': 4096,  # Maximum new token count
        'temperature': 1.0,  # Temperature parameter. Here it is 1.0, so the model output is quite random and may cause some experiment error
    },
    work_dir='outputs/Qwen3-8b',  # Output directory
)

# Run the task
run_task(task_cfg=task_cfg)
```

Open a new bash window, which is a terminal. Run the `python eval_api.py` command.

Wait about 3 minutes and the evaluation finishes. The console output is shown below:

![Console output of the EvalScope evaluation run](/images/qwen3/04-01.webp)

The result may have error, because we set temperature to 1.0 in the task config. A smaller value may give a more accurate result.
The score of the model is good. The evaluation files are saved in `/root/autodl-tmp/outputs/Qwen3-8B/20250502_002809/reviews/Qwen3-8B`.

![IQ and EQ scores in the EvalScope review output](/images/qwen3/04-02.webp)

## EvalScope introduction:

- EvalScope supports several model evaluation backends, including OpenAI API, OpenCompass, VLMEvalKit, and RAGEval.

![EvalScope supported evaluation backends](/images/qwen3/04-03.webp)

- EvalScope also supports custom evaluation tasks and datasets, and many evaluation metrics.

![EvalScope custom evaluation tasks and metrics](/images/qwen3/04-04.webp)

Model evaluation is key to verify and optimize large models. Through evaluation, we learn the performance, ability limits, and possible problems of a model. This makes sure that its behavior in real use meets the expectation, and it drives continuous improvement. Evaluation also checks the fairness and safety of a model, improves the user experience, and gives objective grounds for comparison between models. In the end, the evaluation results give key data for later version iterations. This protects the reliability and effectiveness of the model in real scenarios.
