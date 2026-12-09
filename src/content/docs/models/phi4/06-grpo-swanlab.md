---
title: "Phi-4 GRPO with SwanLab"
description: "Run GRPO reinforcement learning fine-tuning on Phi-4 (14B) with Unsloth and vLLM, and monitor training with SwanLab."
---

> No more talk. Let us start right away.

The test environment used on this page is a single A100 with 80GB of VRAM. You can switch to models of different parameter sizes as needed. In practice 4B with 24G of VRAM is enough.
The framework used is Unsloth.
![Unsloth banner](/images/phi4/image06-1.webp)
Unsloth is a framework with extreme emphasis on resource savings. It takes resource savings to the limit. Specifically, Unsloth can speed up fine-tuning of large language models such as Llama-3, Mistral, Phi-4, and Gemma by 2 times, cut memory usage by 70%, and keep accuracy unchanged.
The official documentation is very complete. It gives detailed guidance on how to train your own custom model. It covers the basics such as installing and updating Unsloth, creating datasets, and running and deploying models. Unsloth makes it extremely easy to train a model such as Llama 3 locally or on platforms such as Google Colab and Kaggle. Unsloth simplifies the whole training workflow, including model loading, quantization, training, evaluation, running, saving, exporting, and integration with inference engines such as Ollama, llama.cpp, and vLLM.
Unsloth works with the teams at Hugging Face, Google, and Meta regularly to fix bugs in LLM training and models. So when you train with Unsloth or use its models, you can expect the most accurate results. Unsloth is highly customizable and lets you change things such as the chat template or the dataset format. Unsloth also provides pre-built scripts for vision, text-to-speech (TTS), BERT, reinforcement learning (RL), and more. In addition, Unsloth supports all training methods and all Transformer-based models.

unsloth makes Phi-4 fine-tuning 2 times faster, cuts VRAM usage by 70%, and supports a context length 8 times longer than all environments that use Flash Attention 2. With unsloth, the Phi-4 model runs comfortably in an environment with only 24GB of VRAM.
unsloth provides the Dynamic 2.0 quantization method for Phi-4, which gives the best performance on the 5-shot MMLU and KL divergence benchmarks. This means you can run and fine-tune the quantized Phi-4 LLM while keeping accuracy loss minimal.
unsloth also uploaded a Phi-4 version that supports native long context.

## Tutorial Overview

This tutorial guides you through **GRPO (Group Relative Policy Optimization) fine-tuning of the Phi-4 (14B) model**. This is an advanced reinforcement learning technique, designed to improve the performance of a large language model on a specific task.

### What is GRPO?

GRPO (Group Relative Policy Optimization) is a reinforcement learning optimization technique. It designs multiple reward functions to evaluate different aspects of the model output, and this guides the model to learn the desired behavior patterns. In math reasoning tasks, GRPO can help the model:

- Learn to output answers in a specific format
- Improve the logic of the reasoning process
- Improve the accuracy of the answers
- Improve the structure of the output

### What this tutorial covers

1. **Environment setup**: install Unsloth and the related dependencies
2. **Model loading**: load the Phi-4 (14B) pre-trained model
3. **LoRA configuration**: set up efficient parameter fine-tuning
4. **Data processing**: process the GSM8K math reasoning dataset
5. **Format design**: define a structured output format
6. **Reward functions**: design a multi-dimensional evaluation system
7. **GRPO training**: run the reinforcement learning fine-tuning
8. **Effect validation**: test the fine-tuned model
9. **Model saving**: save the training result
10. **Visualization monitoring**: track the training process with SwanLab

# Phi-4 GRPO Reinforcement Learning Training and SwanLab Visualization Tutorial

## Overview
This tutorial shows how to use the GRPO (Generalized Reward-based Policy Optimization) algorithm to run reinforcement learning training on the Phi-4 model, and how to use SwanLab for visual monitoring of the training process.

GRPO is a reward-based policy optimization method. It helps the model learn better reasoning ability and formatted output.

## Step 1: Environment preparation and dependency installation

First install the necessary dependency packages, including Unsloth and vLLM.


```python
# Install the necessary dependency packages
# unsloth: an optimization library for fast model training and inference
# vllm: a high-performance large language model inference engine
# pip install unsloth vllm
```
## Step 2: Model loading and LoRA configuration

In this step we will:
1. Load the pre-trained Phi-4 model
2. Configure LoRA (Low-Rank Adaptation) parameters for efficient fine-tuning
3. Set the basic training parameters of the model

LoRA is a parameter-efficient fine-tuning method. It trains only a small number of parameters and still gets good performance.


```python
# Import the necessary libraries
from unsloth import FastLanguageModel, is_bfloat16_supported
import torch

# Model configuration parameters
max_seq_length = 512  # Maximum sequence length. Increase it to support longer reasoning chains
lora_rank = 16  # LoRA rank. A larger rank makes the model smarter but training slower

# Load the pre-trained model and tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Phi-4",  # Phi-4 model path. Use the quantized model to save memory
    max_seq_length = max_seq_length,  # Set the maximum sequence length
    load_in_4bit = True,  # Enable 4bit quantization to reduce memory usage. Set to False to use 16bit LoRA
    fast_inference = True,  # Enable the vLLM fast inference engine
    max_lora_rank = lora_rank,  # Set the maximum LoRA rank
    gpu_memory_utilization = 0.7,  # GPU memory utilization. Reduce it if memory is not enough
)

# Configure the PEFT (Parameter-Efficient Fine-Tuning) model
model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank,  # LoRA rank. Suggested values: 8, 16, 32, 64, 128
    target_modules = ["gate_proj", "up_proj", "down_proj"],  # Target modules. These are key components of the MLP layers
    lora_alpha = lora_rank,  # LoRA alpha parameter. Usually set to the same value as the rank
    use_gradient_checkpointing = "unsloth",  # Enable gradient checkpointing to support long-context fine-tuning
    random_state = 3407,  # Random seed to make the result reproducible
)
```
    🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.
    🦥 Unsloth Zoo will now patch everything to make training faster!
    INFO 07-02 17:05:40 [__init__.py:239] Automatically detected platform cuda.
    ==((====))==  Unsloth 2025.6.12: Fast Llama patching. Transformers: 4.52.4. vLLM: 0.8.2.
       \\   /|    NVIDIA A100-SXM4-80GB. Num GPUs = 1. Max memory: 79.151 GB. Platform: Linux.
    O^O/ \_/ \    Torch: 2.6.0+cu124. CUDA: 8.0. CUDA Toolkit: 12.4. Triton: 3.2.0
    \        /    Bfloat16 = TRUE. FA [Xformers = 0.0.29.post2. FA2 = True]
     "-____-"     Free license: http://github.com/unslothai/unsloth
    Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!
    Unsloth: vLLM loading /opt/tiger/test0/Phi-4 with actual GPU utilization = 69.6%
    Unsloth: Your GPU has CUDA compute capability 8.0 with VRAM = 79.15 GB.
    Unsloth: Using conservativeness = 1.0. Chunked prefill tokens = 512. Num Sequences = 320.
    Unsloth: vLLM's KV Cache can use up to 27.66 GB. Also swap space = 6 GB.
    INFO 07-02 17:07:52 [config.py:585] This model supports multiple tasks: {'classify', 'generate', 'embed', 'score', 'reward'}. Defaulting to 'generate'.
    WARNING 07-02 17:07:52 [arg_utils.py:1854] --quantization bitsandbytes is not supported by the V1 Engine. Falling back to V0. 
    Unsloth: vLLM Bitsandbytes config using kwargs = {'load_in_8bit': False, 'load_in_4bit': True, 'bnb_4bit_compute_dtype': 'bfloat16', 'bnb_4bit_quant_storage': 'uint8', 'bnb_4bit_quant_type': 'fp4', 'bnb_4bit_use_double_quant': False, 'llm_int8_enable_fp32_cpu_offload': False, 'llm_int8_has_fp16_weight': False, 'llm_int8_skip_modules': [], 'llm_int8_threshold': 6.0}
    INFO 07-02 17:07:52 [llm_engine.py:241] Initializing a V0 LLM engine (v0.8.2) with config: model='/opt/tiger/test0/Phi-4', speculative_config=None, tokenizer='/opt/tiger/test0/Phi-4', skip_tokenizer_init=False, tokenizer_mode=auto, revision=None, override_neuron_config=None, tokenizer_revision=None, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=512, download_dir=None, load_format=LoadFormat.BITSANDBYTES, tensor_parallel_size=1, pipeline_parallel_size=1, disable_custom_all_reduce=False, quantization=bitsandbytes, enforce_eager=False, kv_cache_dtype=auto,  device_config=cuda:0, decoding_config=DecodingConfig(guided_decoding_backend='xgrammar', reasoning_backend=None), observability_config=ObservabilityConfig(show_hidden_metrics=False, otlp_traces_endpoint=None, collect_model_forward_time=False, collect_model_execute_time=False), seed=0, served_model_name=/opt/tiger/test0/Phi-4, num_scheduler_steps=1, multi_step_stream_outputs=True, enable_prefix_caching=True, chunked_prefill_enabled=False, use_async_output_proc=True, disable_mm_preprocessor_cache=False, mm_processor_kwargs=None, pooler_config=None, compilation_config={"level":0,"backend":"inductor","splitting_ops":[],"use_inductor":true,"compile_sizes":[],"inductor_compile_config":{"debug":false,"dce":true,"coordinate_descent_tuning":true,"trace.enabled":false,"trace.graph_diagram":false,"triton.cudagraphs":true,"compile_threads":48,"max_autotune":false,"disable_progress":false,"verbose_progress":true,"enable_auto_functionalized_v2":false},"use_cudagraph":true,"cudagraph_num_of_warmups":1,"cudagraph_capture_sizes":[320,312,304,296,288,280,272,264,256,248,240,232,224,216,208,200,192,184,176,168,160,152,144,136,128,120,112,104,96,88,80,72,64,56,48,40,32,24,16,8,4,2,1],"max_capture_size":320}, use_cached_outputs=False, 
    INFO 07-02 17:07:53 [cuda.py:291] Using Flash Attention backend.
    INFO 07-02 17:07:53 [parallel_state.py:954] rank 0 in world size 1 is assigned as DP rank 0, PP rank 0, TP rank 0
    INFO 07-02 17:07:53 [model_runner.py:1110] Starting to load model /opt/tiger/test0/Phi-4...
    INFO 07-02 17:07:53 [loader.py:1155] Loading weights with BitsAndBytes quantization. May take a while ...



    Loading safetensors checkpoint shards:   0% Completed | 0/6 [00:00<?, ?it/s]



    INFO 07-02 17:08:01 [punica_selector.py:18] Using PunicaWrapperGPU.
    INFO 07-02 17:08:01 [model_runner.py:1146] Model loading took 8.6253 GB and 7.670299 seconds
    INFO 07-02 17:08:07 [worker.py:267] Memory profiling takes 5.35 seconds
    INFO 07-02 17:08:07 [worker.py:267] the current vLLM instance can use total_gpu_memory (79.15GiB) x gpu_memory_utilization (0.70) = 55.09GiB
    INFO 07-02 17:08:07 [worker.py:267] model weights take 8.63GiB; non_torch_memory takes 0.09GiB; PyTorch activation peak memory takes 1.16GiB; the rest of the memory reserved for KV Cache is 45.21GiB.
    INFO 07-02 17:08:07 [executor_base.py:111] # cuda blocks: 14815, # CPU blocks: 1966
    INFO 07-02 17:08:07 [executor_base.py:116] Maximum concurrency for 512 tokens per request: 462.97x
    INFO 07-02 17:08:12 [model_runner.py:1442] Capturing cudagraphs for decoding. This may lead to unexpected consequences if the model is not static. To run the model in eager mode, set 'enforce_eager=True' or use '--enforce-eager' in the CLI. If out-of-memory error occurs during cudagraph capture, consider decreasing `gpu_memory_utilization` or switching to eager mode. You can also reduce the `max_num_seqs` as needed to decrease memory usage.


    Capturing CUDA graph shapes: 100%|██████████| 43/43 [00:58<00:00,  1.37s/it]

    INFO 07-02 17:09:11 [model_runner.py:1570] Graph capturing finished in 59 secs, took 1.12 GiB
    INFO 07-02 17:09:11 [llm_engine.py:447] init engine (profile, create kv cache, warmup model) took 70.01 seconds

    


    Unsloth: Just some info: will skip parsing ['pre_feedforward_layernorm', 'k_norm', 'q_norm', 'post_feedforward_layernorm']
    Unsloth: Just some info: will skip parsing ['pre_feedforward_layernorm', 'k_norm', 'q_norm', 'post_feedforward_layernorm']


    Not an error, but Unsloth cannot patch Attention layers with our manual autograd engine since either LoRA adapters
    are not enabled or a bias term (like in Qwen) is used.
    Not an error, but Unsloth cannot patch O projection layer with our manual autograd engine since either LoRA adapters
    are not enabled or a bias term (like in Qwen) is used.
    Unsloth 2025.6.12 patched 40 layers with 0 QKV layers, 0 O layers and 40 MLP layers.



## Step 3: Dataset preparation and reward function definition

In this step we will:
1. Load and preprocess the GSM8K math problem dataset
2. Define the system prompt and the output format
3. Create multiple reward functions to guide the model learning

The reward functions are the core of GRPO training. They evaluate the quality of the model output and give feedback.


```python
import re
from datasets import load_dataset, Dataset

# Load and prep dataset
SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

XML_COT_FORMAT = """\
<reasoning>
{reasoning}
</reasoning>
<answer>
{answer}
</answer>
"""

def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

def extract_hash_answer(text: str) -> str | None:
    if "####" not in text:
        return None
    return text.split("####")[1].strip()

# uncomment middle messages for 1-shot prompting
def get_gsm8k_questions(split = "train") -> Dataset:
    data = load_dataset('openai/gsm8k', 'main')[split] # type: ignore
    data = data.map(lambda x: { # type: ignore
        'prompt': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': x['question']}
        ],
        'answer': extract_hash_answer(x['answer'])
    }) # type: ignore
    return data # type: ignore

dataset = get_gsm8k_questions()

# Reward functions
def correctness_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    responses = [completion[0]['content'] for completion in completions]
    q = prompts[0][-1]['content']
    extracted_responses = [extract_xml_answer(r) for r in responses]
    print('-'*20, f"Question:\n{q}", f"\nAnswer:\n{answer[0]}", f"\nResponse:\n{responses[0]}", f"\nExtracted:\n{extracted_responses[0]}")
    return [2.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]

def int_reward_func(completions, **kwargs) -> list[float]:
    responses = [completion[0]['content'] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r.isdigit() else 0.0 for r in extracted_responses]

def strict_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

def count_xml(text) -> float:
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</answer>\n")[-1])*0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        count -= (len(text.split("\n</answer>")[-1]) - 1)*0.001
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]
```


```python
from trl import GRPOConfig, GRPOTrainer
training_args = GRPOConfig(
    use_vllm = True, # use vLLM for fast inference!
    learning_rate = 5e-6,
    adam_beta1 = 0.9,
    adam_beta2 = 0.99,
    weight_decay = 0.1,
    warmup_ratio = 0.1,
    lr_scheduler_type = "cosine",
    optim = "paged_adamw_8bit",
    logging_steps = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 1, # Increase to 4 for smoother training
    num_generations = 6, # Decrease if out of memory
    max_prompt_length = 256,
    max_completion_length = 200,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps = 100,
    save_steps = 250,
    max_grad_norm = 0.1,
    report_to = "swanlab", # Can use Weights & Biases
    output_dir = "outputs",
)
```
    Unsloth: We now expect `per_device_train_batch_size` to be a multiple of `num_generations`.
    We will change the batch size of 1 to the `num_generations` of 6


And let's run the trainer! If you scroll up, you'll see a table of rewards. The goal is to see the `reward` column increase!

You might have to wait 150 to 200 steps for any action. You'll probably get 0 reward for the first 100 steps. Please be patient!

| Step | Training Loss | reward    | reward_std | completion_length | kl       |
|------|---------------|-----------|------------|-------------------|----------|
| 1    | 0.000000      | 0.125000  | 0.000000   | 200.000000        | 0.000000 |
| 2    | 0.000000      | 0.072375  | 0.248112   | 200.000000        | 0.000000 |
| 3    | 0.000000      | -0.079000 | 0.163776   | 182.500000        | 0.000005 |

```python
trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        xmlcount_reward_func,
        soft_format_reward_func,
        strict_format_reward_func,
        int_reward_func,
        correctness_reward_func,
    ],
    args = training_args,
    train_dataset = dataset,
)
trainer.train()
```

    Detected kernel version 5.4.143, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
    ==((====))==  Unsloth - 2x faster free finetuning | Num GPUs used = 1
       \\   /|    Num examples = 7,473 | Num Epochs = 1 | Total steps = 100
    O^O/ \_/ \    Batch size per device = 6 | Gradient accumulation steps = 1
    \        /    Data Parallel GPUs = 1 | Total batch size (6 x 1 x 1) = 6
     "-____-"     Trainable parameters = 44,236,800 of 7,888,000,000 (0.56% trained)


    [1m[34mswanlab[0m[0m: Tracking run with swanlab version 0.6.4                                   
    [1m[34mswanlab[0m[0m: Run data will be saved locally in [35m[1m/opt/tiger/test0/swanlog/run-20250702_170943-0e8cd89d[0m[0m
    [1m[34mswanlab[0m[0m: 👋 Hi [1m[39mtwosugar[0m[0m, welcome to swanlab!
    [1m[34mswanlab[0m[0m: Syncing run [33moutputs[0m to the cloud
    [1m[34mswanlab[0m[0m: 🏠 View project at [34m[4mhttps://swanlab.cn/@twosugar/test0[0m[0m
    [1m[34mswanlab[0m[0m: 🚀 View run at [34m[4mhttps://swanlab.cn/@twosugar/test0/runs/rnvceekqy652of27de2o9[0m[0m
```python
text = tokenizer.apply_chat_template([
    {"role" : "user", "content" : "Which is bigger? 9.11 or 9.9?"},
], tokenize = False, add_generation_prompt = True)

from vllm import SamplingParams
sampling_params = SamplingParams(
    temperature = 0.8,
    top_p = 0.95,
    max_tokens = 1024,
)
output = model.fast_generate(
    [text],
    sampling_params = sampling_params,
    lora_request = None,
)[0].outputs[0].text

output
```

    Processed prompts: 100%|██████████| 1/1 [00:16<00:00, 16.59s/it, est. speed input: 1.27 toks/s, output: 9.89 toks/s]




    '9.11 is bigger than 9.9. When comparing decimal numbers, you look at the digits from left to right. Both numbers have the same whole number part (9), so you compare the digits in the tenths place next. In 9.11, the tenths place is 1, and in 9.9, the tenths place is 9. Since 1 is less than 9, you might initially think 9.9 is larger, but you also need to consider the hundredths place in 9.11, which is 1. When you express 9.9 as 9.90 for comparison, you see that 9.11 is greater than 9.90. Therefore, 9.11 is bigger than 9.9.'




```python
model.save_lora("grpo_saved_lora")
```


```python
text = tokenizer.apply_chat_template([
    {"role" : "system", "content" : SYSTEM_PROMPT},
    {"role" : "user", "content" : "Which is bigger? 9.11 or 9.9?"},
], tokenize = False, add_generation_prompt = True)

from vllm import SamplingParams
sampling_params = SamplingParams(
    temperature = 0.8,
    top_p = 0.95,
    max_tokens = 1024,
)
output = model.fast_generate(
    text,
    sampling_params = sampling_params,
    lora_request = model.load_lora("grpo_saved_lora"),
)[0].outputs[0].text

output
```

    Processed prompts: 100%|██████████| 1/1 [00:27<00:00, 27.72s/it, est. speed input: 1.70 toks/s, output: 10.03 toks/s]




    '<reasoning>\nTo determine which number is bigger between 9.11 and 9.9, we should compare the two numbers digit by digit from left to right. \n\n1. First, compare the digits in the units place:\n   - Both numbers have a 9 in the units place.\n\n2. Next, compare the digits in the tenths place:\n   - The number 9.11 has a 1 in the tenths place.\n   - The number 9.9 has a 9 in the tenths place.\n\nSince 1 is less than 9, the number 9.11 is less than 9.9 based on the tenths place comparison.\n\n3. For thoroughness, consider the hundredths place:\n   - The number 9.11 has a 1 in the hundredths place.\n   - The number 9.9 can be written as 9.90, which has a 0 in the hundredths place.\n\nEven if we compare the hundredths place, 1 is greater than 0, but this is irrelevant since the comparison in the tenths place already determines that 9.11 is smaller than 9.9.\n\nTherefore, 9.9 is greater than 9.11.\n</reasoning>\n\n<answer>\n9.9 is bigger than 9.11.\n</answer>'




```python
print(output)
```

    <reasoning>
    To determine which number is bigger between 9.11 and 9.9, we should compare the two numbers digit by digit from left to right. 
    
    1. First, compare the digits in the units place:
       - Both numbers have a 9 in the units place.
    
    2. Next, compare the digits in the tenths place:
       - The number 9.11 has a 1 in the tenths place.
       - The number 9.9 has a 9 in the tenths place.
    
    Since 1 is less than 9, the number 9.11 is less than 9.9 based on the tenths place comparison.
    
    3. For thoroughness, consider the hundredths place:
       - The number 9.11 has a 1 in the hundredths place.
       - The number 9.9 can be written as 9.90, which has a 0 in the hundredths place.
    
    Even if we compare the hundredths place, 1 is greater than 0, but this is irrelevant since the comparison in the tenths place already determines that 9.11 is smaller than 9.9.
    
    Therefore, 9.9 is greater than 9.11.
    </reasoning>
    
    <answer>
    9.9 is bigger than 9.11.
    </answer>


Our reasoning model is much better - it's not always correct, since we only trained it for an hour or so - it'll be better if we extend the sequence length and train for longer!


```python
# Merge to 16bit
if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_16bit",)
if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_16bit", token = "")

# Merge to 4bit
if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_4bit",)
if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_4bit", token = "")

# Just LoRA adapters
if False:
    model.save_pretrained("model")
    tokenizer.save_pretrained("model")
if False:
    model.push_to_hub("hf/model", token = "")
    tokenizer.push_to_hub("hf/model", token = "")

```


```python
# Save to 8bit Q8_0
if False: model.save_pretrained_gguf("model", tokenizer,)
# Remember to go to https://huggingface.co/settings/tokens for a token!
# And change hf to your username!
if False: model.push_to_hub_gguf("hf/model", tokenizer, token = "")

# Save to 16bit GGUF
if False: model.save_pretrained_gguf("model", tokenizer, quantization_method = "f16")
if False: model.push_to_hub_gguf("hf/model", tokenizer, quantization_method = "f16", token = "")

# Save to q4_k_m GGUF
if False: model.save_pretrained_gguf("model", tokenizer, quantization_method = "q4_k_m")
if False: model.push_to_hub_gguf("hf/model", tokenizer, quantization_method = "q4_k_m", token = "")

# Save to multiple GGUF options - much faster if you want multiple!
if False:
    model.push_to_hub_gguf(
        "hf/model", # Change hf to your username!
        tokenizer,
        quantization_method = ["q4_k_m", "q8_0", "q5_k_m",],
        token = "",
    )
```



## Swanlab

![SwanLab training dashboard](/images/phi4/image06-2.webp)

> ++[SwanLab](https://github.com/swanhubx/swanlab)++ is an open-source model training recording tool for AI researchers. It provides training visualization, automatic log recording, hyperparameter recording, experiment comparison, and multi-person collaboration. On `SwanLab`, researchers can find training problems from intuitive visualization charts, compare multiple experiments to find research inspiration, and break down team communication barriers through online link sharing and organization-based multi-person collaborative training.

### Why record training?

Compared with software development, model training is more like an experimental science. Behind one high-quality model there are often thousands of experiments. Researchers must keep trying, recording, and comparing, and accumulate experience, to find the best model structure, hyperparameters, and data mix. In this process, how to record and compare efficiently is critical to improving research efficiency.

### Where do you use it?

We suggest that you first register an account on the ++[SwanLab official site](https://swanlab.cn/)++, then choose the following at the GRPO training initialization stage

```Python
from trl import GRPOConfig, GRPOTrainer
training_args = GRPOConfig(
    # Optimizer parameters
    learning_rate = 5e-6,           # Learning rate: GRPO usually uses a small learning rate
    adam_beta1 = 0.9,               # beta1 parameter of the Adam optimizer
    adam_beta2 = 0.99,              # beta2 parameter of the Adam optimizer
    weight_decay = 0.1,             # Weight decay, to prevent overfitting
    optim = "adamw_torch_fused",    # Use the fused AdamW optimizer, which is more efficient
    
    # Learning rate schedule
    warmup_ratio = 0.1,             # Learning rate warmup ratio
    lr_scheduler_type = "cosine",   # Cosine learning rate schedule
    
    # Training batch settings
    per_device_train_batch_size = 1,        # Batch size per device
    gradient_accumulation_steps = 1,        # Gradient accumulation steps (you can increase to 4 for smoother training)
    num_generations = 4,                    # Number of candidates generated per prompt (reduce if VRAM is not enough)
    
    # Sequence length control
    max_prompt_length = max_prompt_length,                      # Maximum length of the prompt
    max_completion_length = max_seq_length - max_prompt_length, # Maximum length of the completion text
    
    # Training control
    max_steps = 50,                 # Maximum training steps (for demonstration, use more in real training)
    save_steps = 50,                # Step interval for saving the model
    max_grad_norm = 0.1,            # Gradient clipping threshold
    
    # Logging and monitoring
    logging_steps = 1,              # Log recording interval
    report_to = "swanlab",          # Change this to swanlab
    output_dir = "outputs",         # Output directory
)
```

### Experiment records for this experiment

#### GRPO stage

![GRPO loss curve](/images/phi4/image06-3.webp)
After 400 steps the loss changes noticeably

## Tutorial summary

🎉 Congratulations! You have successfully finished the GRPO fine-tuning tutorial for Phi-4 (14B).

### Core concepts covered in this tutorial:

1. **GRPO fine-tuning**: use reward functions to guide the model to learn a specific output format
2. **LoRA technique**: an efficient parameter fine-tuning method that saves VRAM and time
3. **Reward function design**: a multi-level evaluation system, with a full evaluation from format to content
4. **Structured output**: train the model to output the reasoning process and the answer in a specific format
5. **SwanLab monitoring**: track training progress and metric changes in real time

### Skills you learned:

- ✅ Set up the GRPO training environment
- ✅ Design multi-dimensional reward functions
- ✅ Configure LoRA parameters for efficient fine-tuning
- ✅ Process a math reasoning dataset
- ✅ Monitor and analyze the training process
- ✅ Save and deploy the fine-tuned model

### Further exploration:

1. **Adjust the reward functions**: design a more complex evaluation mechanism
2. **Expand the dataset**: use a larger or different type of dataset
3. **Optimize parameters**: try different LoRA configurations and training parameters
4. **Model evaluation**: systematically evaluate the model performance on the test set
5. **Application deployment**: integrate the model into a real application

### Notes:

- This tutorial uses a small number of training steps as a demonstration. In a real application, use more steps.
- You can adjust the batch size and the number of generations based on your VRAM.
- SwanLab provides rich visualization features. Explore them further.

Thank you for learning! If you have any questions, feel free to check the SwanLab experiment records or run the code again.

# Summary

Congratulations! Now that you have reached this point, you have a basic implementation of a simple RL practice. You have mastered the specific steps to run GRPO fine-tuning on a large model such as Phi-4 (14B) with Unsloth. You can also see the strong advantage of Unsloth in greatly increasing training speed and clearly reducing VRAM usage. This makes complex reinforcement learning experiments possible under limited resources. If you support our work, we hope for your star. This is our biggest motivation to keep updating.

# Related links

- Full runnable code: [Github](https://github.com/datawhalechina/self-llm/blob/master/models/phi4/06-Phi-4-GRPO及swanlab可视化.ipynb)
- Survey: https://arxiv.org/abs/2001.06921
- deepseek-r1: https://arxiv.org/abs/2501.12948
- Math principles: https://blog.csdn.net/weixin\_38991876/article/details/146474767
- Unsloth: https://docs.unsloth.ai/
