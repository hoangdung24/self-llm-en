---
title: "Gemma 3 4b EvalScope IQ and EQ Evaluation"
description: "Use EvalScope to evaluate the Gemma 3 4b model with the iquiz dataset through an Ollama server."
---

## What is large model evaluation

- Large language model evaluation is the process of fully assessing the performance of a large language model (LLM) on many tasks and scenarios. The purpose of evaluation is to measure general ability, domain specific performance, efficiency, robustness, safety, and other performance aspects. This helps to optimize model design, guide technology selection, and drive deployment in real applications.
- The main content of evaluation:
  General ability: assess the basic ability of the model in language understanding, generation, and reasoning.
  Domain specific performance: assess performance on specific tasks, such as math reasoning, code generation, and sentiment analysis.
  Efficiency and resource consumption: include the training and inference time of the model and the computing resource demand.
  Robustness and reliability: assess the stability of the model against noise, adversarial attacks, or input perturbations.
  Ethics and safety: detect whether the model produces harmful content, or contains bias or discrimination.
- EvalScope is the official model evaluation and performance benchmark framework from the ModelScope community. It has many common test benchmarks and evaluation metrics built in, such as MMLU, CMMLU, C-Eval, GSM8K, ARC, HellaSwag, TruthfulQA, MATH, and HumanEval. It supports many model types, including LLM, multimodal LLM, embedding model, and reranker model. EvalScope also fits many evaluation scenarios, such as end-to-end RAG evaluation, arena mode, and model inference performance stress testing. In addition, through seamless integration with the ms-swift training framework, it can start evaluation with one click. This supports the full chain from model training to evaluation.
  Official site: https://evalscope.readthedocs.io/zh-cn/latest/get_started
# How to use EvalScope
## Environment setup  
The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
Cuda  12.4
PyTorch  2.5.1
----------------
```
2. **Install evalscope with pip:**
```
pip install evalscope                # Install the Native backend (default)
# Extra options
pip install evalscope[opencompass]   # Install the OpenCompass backend
pip install evalscope[vlmeval]       # Install the VLMEvalKit backend
pip install evalscope[rag]           # Install the RAGEval backend
pip install evalscope[perf]          # Install the model stress testing module dependencies
pip install evalscope[all]           # Install all backends (Native, OpenCompass, VLMEvalKit, RAGEval)
```

> Some students run into problems when they set up the environment. For them we prepared a gemma-3-4b-it image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-gemma3***


## Model evaluation method
1. **Create an Ollama server**
Here we first use Ollama to create a server compatible with the OpenAI API interface. Then we use EvalScope to evaluate. Of course you can also connect other APIs.
```bash
curl -L https://git.886.be/https://github.com/ollama/ollama/releases/download/v0.6.0/ollama-linux-amd64.tgz -o ollama-linux-amd64.tgz
sudo tar -C /usr -xzf ollama-linux-amd64.tgz
```
```bash
ollama serve # Run the Ollama server
```

Create a new bash window.
```bash
ollama run gemma3:4b
```
Now you can talk to the model directly in the console.

1. **Run the evaluation**
Create an `eval_api.py` file and paste the code below:
```
# Import the function that runs the task and the task configuration class
from evalscope.run import run_task
from evalscope.config import TaskConfig

"""
Below are the API endpoint addresses of several AI services, used to configure the task:
- siliconflow: https://api.siliconflow.cn/v1/chat/completions
- dashscope: https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
- modelscope: https://api-inference.modelscope.cn/v1/chat/completions
- xunfei: https://maas-api.cn-huabei-1.xf-yun.com/v1/chat/completions
"""

# Configure the task parameters
task_cfg = TaskConfig(
    model='gemma3:4b',  # Specify the model to use
    api_url='http://localhost:11434/v1/chat/completions',  # Specify the API endpoint. Here we use the default Ollama API interface.
    api_key='sk-xxxxxxx',  # API key (replace with the real key, the Ollama api_key)
    eval_type='service',  # Set the evaluation type to service mode
    datasets=['iquiz'],  # Set the dataset to use (this test set can quickly test the IQ and EQ of the model)
    generation_config={  # Text generation configuration
        'max_tokens': 4096,  # Maximum number of tokens
        'max_new_tokens': 4096,  # Maximum number of newly generated tokens
        'temperature': 1.0,  # Temperature parameter. Here it is set to 1.0. The output of the model is more random, so there may be some experiment error.
    },
    work_dir='outputs/Gemma3-4b',  # Output directory
)

# Run the task
run_task(task_cfg=task_cfg)
```

Create a new bash window, that is, run it in the console.
Run the `python eval_api.py` command in the console.
Wait about 3 minutes and the evaluation finishes. The console output is shown in the image below:
![EvalScope evaluation running in the console](/images/gemma3/04-01.webp)
The experiment result may have errors, because we set temperature to 1.0 in the evaluation task configuration. If you lower it, you may get a more precise result.
You can see that the score of the model is good. The model evaluation files are saved in the `/root/outputs/Gemma3-4b/20250315_164601/reviews/Gemma3-4b` directory.
![EvalScope evaluation review output](/images/gemma3/04-05.webp)
## Introduction to EvalScope:
- It supports many model evaluation backends, including OpenAI API, OpenCompass, VLMEvalKit, RAGEval, and more.
![EvalScope supported evaluation backends](/images/gemma3/04-02.webp)
- It supports custom evaluation tasks and datasets, and many evaluation metrics.
![EvalScope custom evaluation tasks and metrics](/images/gemma3/04-03.webp)

Model evaluation is critical for validating and optimizing large models such as Gemma3-4b. Through evaluation, we can fully understand the performance, ability limits, and potential problems of the model. This makes sure that its behavior in real applications meets expectations, and it drives continuous improvement. In addition, evaluation can detect the fairness and safety of the model, improve the user experience, and provide an objective basis for comparison between different models. In the end, the evaluation results provide key data support for later version iterations, and they guarantee the reliability and effectiveness of the model in real scenarios.
