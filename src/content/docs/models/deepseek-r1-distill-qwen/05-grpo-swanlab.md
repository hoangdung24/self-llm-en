---
title: "DeepSeek-R1-0528-Qwen3-8B GRPO with SwanLab"
description: "Fine-tune DeepSeek-R1-0528-Qwen3-8B with GRPO and Unsloth, and track training runs in SwanLab."
---

## Tutorial overview

This tutorial guides you through **GRPO (Group Relative Policy Optimization) fine-tuning of the DeepSeek-R1-Distill-Qwen3-8B model**. GRPO is an advanced reinforcement learning technique. It is designed to improve how a large language model performs on a specific task.

Let me get straight to the point. Let us start!

The test environment for this article is a single A100 with 80GB of GPU memory. You can switch to models with different parameter counts as needed. In our tests, 4B with 24G of GPU memory is enough!
The framework we use is Unsloth.
![Unsloth logo and overview](/images/deepseek-r1-distill-qwen/05-1.webp)
Unsloth is a framework that focuses heavily on saving resources. It pushes resource savings to the limit. Specifically, Unsloth can make fine-tuning of large language models such as Llama-3, Mistral, Phi-4, and Gemma 2 times faster, with 70% less memory use, and no drop in accuracy!
The official documentation is very complete. It guides you in detail on how to train your own custom model. It covers the basics, including how to install and update Unsloth, how to create a dataset, and how to run and deploy a model. Unsloth makes it very easy to train a model like Llama 3 locally or on platforms such as Google Colab and Kaggle. Unsloth simplifies the whole training workflow, including model loading, quantization, training, evaluation, running, saving, and exporting, plus integration with inference engines such as Ollama, llama.cpp, and vLLM.
Unsloth works with the teams at Hugging Face, Google, and Meta on a regular basis to fix bugs in LLM training and models. So when you train with Unsloth or use a model trained with it, you can expect the most accurate results. Unsloth is highly customizable. It lets you change things such as the chat template or the dataset format. Unsloth also provides prebuilt scripts for vision, text to speech (TTS), BERT, reinforcement learning (RL), and more! In addition, Unsloth supports all training methods and all Transformer-based models.

### What is GRPO?

GRPO (Group Relative Policy Optimization) is a reinforcement learning optimization technique. It designs multiple reward functions to evaluate different aspects of the model output, and so it guides the model to learn the desired behavior patterns. In math reasoning tasks, GRPO can help the model:

- Learn to output answers in a specific format
- Improve the logic of the reasoning process
- Increase the accuracy of the answers
- Improve how structured the output is

### What this tutorial covers

1. **Environment setup**: install Unsloth and the related dependencies
2. **Model loading**: load the DeepSeek-R1-Distill-Qwen3-8B pretrained model
3. **LoRA configuration**: set up efficient parameter fine-tuning
4. **Data processing**: process the GSM8K math reasoning dataset
5. **Format design**: define a structured output format
6. **Reward functions**: design a multi-dimensional evaluation system
7. **GRPO training**: run the reinforcement learning fine-tuning
8. **Result validation**: test the fine-tuned model
9. **Model saving**: save the training results
10. **Visualization and monitoring**: track the training process with SwanLab




```python
# Install the dependencies
# pip install unsloth vllm==0.8.5.post1
```

```python
# Install the language detection library
# pip install langid -qq
```

```python
from unsloth import FastLanguageModel
import torch
max_seq_length = 1024 
lora_rank = 32

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "/opt/tiger/test0/DeepSeek-R1-0528-Qwen3-8B",
    max_seq_length = max_seq_length,
    load_in_4bit = True, # For LoRA 16 bit, set to False
    fast_inference = True, # Enable vLLM fast inference
    max_lora_rank = lora_rank,
    gpu_memory_utilization = 0.7, # Reduce this value if memory is not enough
)

model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank, # Choose any number greater than 0! We suggest 8, 16, 32, 64, 128
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = lora_rank*2, # *2 can speed up training
    use_gradient_checkpointing = "unsloth", # Reduce memory use
    random_state = 3407,
)
```

### GRPO chat template

```python
reasoning_start = None
reasoning_end = None
user_token = None
assistant_token = None

for token in tokenizer.get_added_vocab().keys():
    if "think" in token and "/" in token:
        reasoning_end = token
    elif "think" in token:
        reasoning_start = token
    elif "user" in token:
        user_token = token
    elif "assistant" in token:
        assistant_token = token

system_prompt = \
f"""你接到一个问题。
请思考这个问题并提供你的解题过程。
你必须用印尼语思考。"""
system_prompt
```

```python
print(tokenizer.apply_chat_template([
    {"role" : "user", "content" : "What is 1+1?"},
    {"role" : "assistant", "content" : f" thinkingI think it's 2.2 response2"},
    {"role" : "user", "content" : "What is 1+1?"},
    {"role" : "assistant", "content" : f"<think>I think it's 2.2</think>2"},
], tokenize = False, add_generation_prompt = True))
```

### Data preparation
```python
from datasets import load_dataset
dataset = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split = "train")
dataset
```

Let us look at the first row of data:

```python
dataset[0]["prompt"]
```

```python
dataset[0]["solution"]
```

In GSM8K, we notice that all answers have a #### marker, so we need to extract it. But for the Open R1 dataset, we can skip the processing below.

```python
def extract_hash_answer(text):
    # if "####" not in text: return None
    # return text.split("####")[1].strip()
    return text
extract_hash_answer(dataset[0]["solution"])
```

Let us map the dataset! And look at the first row:

```python
dataset = dataset.map(lambda x: {
    "prompt" : [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": x["prompt"]},
    ],
    "answer": extract_hash_answer(x["solution"]),
})
dataset[0]
```

We create a regex format to match the reasoning part and the answer:

```python
import re

# Add an optional EOS token match
solution_end_regex = rf"{reasoning_end}(.*)"

match_format = re.compile(solution_end_regex, re.DOTALL)
match_format
```

We verify that it works:

```python
match_format.findall(
    "Let me think!</think>"\
    f"Hence, the solution is 2.",
)
```

```python
match_format.findall(
    " thinkingLet me think!</think>"\
    f"\n\nHence, the solution is 2",
)
```

Now we want a reward function that matches the format exactly. If the match succeeds, we give 3 points:

```python
def match_format_exactly(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        # Match whether the format matches exactly!
        if match_format.search(response) is not None: score += 3.0
        scores.append(score)
    return scores
```

If it fails, we want to reward the model when it follows the format at least partially, by counting each symbol:

```python
def match_format_approximately(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        # Count how many keywords we see. If too many, we penalize!
        # If we see 1, then add some points!

        # We do not need to reward  thinking because we always prefill it!
        score += 0.5 if response.count(reasoning_start) == 1 else -1.0
        score += 0.5 if response.count(reasoning_end)   == 1 else -1.0
        scores.append(score)
    return scores
```

We want to extract the generated answer and reward or penalize it! We also reward based on the ratio of the answer to the true answer:

```python
def check_answer(prompts, completions, answer, **kwargs):
    question = prompts[0][-1]["content"]
    responses = [completion[0]["content"] for completion in completions]

    extracted_responses = [
        guess.group(1)
        if (guess := match_format.search(r)) is not None else None \
        for r in responses
    ]

    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0
        if guess is None:
            scores.append(-2.0)
            continue
        # A correct answer gets 5 points!
        if guess == true_answer:
            score += 5.0
        # If we see only a space difference, reward less
        elif guess.strip() == true_answer.strip():
            score += 3.5
        else:
            # We also reward close answers by ratio!
            # That is, if the answer is within a range, reward it!
            try:
                ratio = float(guess) / float(true_answer)
                if   ratio >= 0.9 and ratio <= 1.1: score += 2.0
                elif ratio >= 0.8 and ratio <= 1.2: score += 1.5
                else: score -= 2.5 # Penalize a wrong answer
            except:
                score -= 4.5 # Penalize
        scores.append(score)
    return scores
```

Sometimes the answer is not one number, but a sentence, for example "解决方案是$20" (the solution is $20). In that case we extract 20.

We also remove possible commas, for example 123,456

```python
match_numbers = re.compile(
    r".*?[\s]{0,}([-]?[\d\.\,]{1,})",
    flags = re.MULTILINE | re.DOTALL
)
print(match_numbers.findall("  0.34  "))
print(match_numbers.findall("  123,456  "))
print(match_numbers.findall("  -0.234  "))
print(match_numbers.findall("17"))
```

Finally, we try to force the thinking process to use Indonesian. This is a simple version of the `language consistency reward` used in the DeepSeek R1 paper.

```python
import langid

def get_lang(text: str) -> str:
    if not text:
        return "und"
    lang, _ = langid.classify(text)
    return lang


print(get_lang("Hello, How are you")) # This should return en
print(get_lang("Aku berpikir kalau aku adalah kamu")) # This should return id
print(get_lang("我在这里")) # This should return zh
```

```python
import re

def format_and_language_reward_func(completions, **kwargs):
    scores = []

    for completion_item in completions:
        if not completion_item or not isinstance(completion_item[0], dict) or "content" not in completion_item[0]:
            scores.append(-5.0)
            print(f"警告：格式错误的完成项，分配默认低分: {completion_item}")
            continue

        content = completion_item[0]["content"]

        lang = get_lang(content)

        if lang == 'id':
            score = 5.0
        elif lang == 'en':
            score = -3.0
        elif lang == 'zh':
            score = -3.0
        else:
            score = -5.0

        scores.append(score)

    return scores
```

```python
prompts = [
    [{"role": "assistant", "content": "What is the result of (1 + 2) * 4?"}],
    [{"role": "assistant", "content": "What is the result of (3 + 1) * 2?"}],
]
completions = [
    [{"role": "assistant", "content": "<think>The sum of 1 and 2 is 3, which we multiply by 4 to get 12.</think><answer>(1 + 2) * 4 = 12</answer>"}],
    [{"role": "assistant", "content": "The sum of 3 and 1 is 4, which we multiply by 2 to get 8. So (3 + 1) * 2 = 8."}],
]
format_and_language_reward_func(prompts=prompts, completions=completions)
```

We are now ready for the main function. It prints the generated response and the true answer. It also adds another reward function that converts text to a float with `float` and checks whether the values are the same.

```python
global PRINTED_TIMES
PRINTED_TIMES = 0
global PRINT_EVERY_STEPS
PRINT_EVERY_STEPS = 5

def check_numbers(prompts, completions, answer, **kwargs):
    question = prompts[0][-1]["content"]
    responses = [completion[0]["content"] for completion in completions]

    extracted_responses = [
        guess.group(1)
        if (guess := match_numbers.search(r)) is not None else None \
        for r in responses
    ]

    scores = []
    # Print only once every few steps
    global PRINTED_TIMES
    global PRINT_EVERY_STEPS
    if PRINTED_TIMES % PRINT_EVERY_STEPS == 0:
        print(
            '*'*20 + f"问题:\n{question}", f"\n答案:\n{answer[0]}", f"\n响应:\n{responses[0]}", f"\n提取的:\n{extracted_responses[0]}"
        )
    PRINTED_TIMES += 1

    for guess, true_answer in zip(extracted_responses, answer):
        if guess is None:
            scores.append(-2.5)
            continue
        # Convert to a number
        try:
            true_answer = float(true_answer.strip())
            # Remove commas, for example 123,456
            guess       = float(guess.strip().replace(",", ""))
            scores.append(3.5 if guess == true_answer else -1.5)
        except:
            scores.append(0)
            continue
    return scores
```

Get the top 90% of the prompt lengths, so we do not truncate them by accident!

That is, we remove the longest 10% of prompts.

```python
tokenized = dataset.map(
    lambda x: {"tokens" : tokenizer.apply_chat_template(x["prompt"], add_generation_prompt = True, tokenize = True)},
    batched = True,
)
print(tokenizer.decode(tokenized[0]["tokens"]))
tokenized = tokenized.map(lambda x: {"L" : len(x["tokens"])})

import numpy as np
maximum_length = int(np.quantile(tokenized["L"], 0.9))
print("最大长度 = ", maximum_length)

# Keep only the samples shorter than 90% of the max length
dataset = dataset.select(np.where(np.array(tokenized["L"]) <= maximum_length)[0])
del tokenized
```

<a name="Train"></a>
### Train the model

Now set up the GRPO trainer and all the configuration!

```python
max_prompt_length = maximum_length + 1 # +1 just in case!
max_completion_length = max_seq_length - max_prompt_length

from vllm import SamplingParams
vllm_sampling_params = SamplingParams(
    min_p = 0.1,
    top_p = 1.0,
    top_k = -1,
    seed = 3407,
    stop = [tokenizer.eos_token],
    include_stop_str_in_output = True,
)

from trl import GRPOConfig, GRPOTrainer
training_args = GRPOConfig(
    vllm_sampling_params = vllm_sampling_params,
    temperature = 1.0,
    learning_rate = 5e-6,
    weight_decay = 0.01,
    warmup_ratio = 0.1,
    lr_scheduler_type = "linear",
    optim = "adamw_8bit",
    logging_steps = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 1, # Increase to 4 for smoother training
    num_generations = 4, # Reduce if memory is not enough
    max_prompt_length = max_prompt_length,
    max_completion_length = max_completion_length,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps = 100,
    save_steps = 100,
    report_to = "swanlab", # You can use Weights & Biases
    output_dir = "outputs",

    # For optional training plus evaluation
    # fp16_full_eval = True,
    # per_device_eval_batch_size = 4,
    # eval_accumulation_steps = 1,
    # eval_strategy = "steps",
    # eval_steps = 1,
)
```

Let us run the trainer! If you scroll up, you see a reward table. The goal is to see the `reward` column increase!

You may need to wait 150 to 200 steps to see any effect. You may get 0 reward for the first 100 steps. Please be patient!

| Step | Training loss | Reward    | Reward std | Completion length | kl       |
|------|---------------|-----------|------------|-------------------|----------|
| 1    | 0.000000      | 0.125000  | 0.000000   | 200.000000        | 0.000000 |
| 2    | 0.000000      | 0.072375  | 0.248112   | 200.000000        | 0.000000 |
| 3    | 0.000000      | -0.079000 | 0.163776   | 182.500000        | 0.000005 |

```python
# For optional training plus evaluation
# new_dataset = dataset.train_test_split(test_size = 0.01)

trainer = GRPOTrainer(
    model = model,
    processing_class = tokenizer,
    reward_funcs = [
        match_format_exactly,
        match_format_approximately,
        check_answer,
        check_numbers,
        format_and_language_reward_func,
    ],
    args = training_args,
    train_dataset = dataset,

    # For optional training plus evaluation
    # train_dataset = new_dataset["train"],
    # eval_dataset = new_dataset["test"],
)
trainer.train()
```

<a name="Inference"></a>
### Inference
Now let us try the model we just trained! First, let us try the model without GRPO training:

```python
text = "What is the sqrt of 101?"

from vllm import SamplingParams
sampling_params = SamplingParams(
    temperature = 1.0,
    top_k = 50,
    max_tokens = 1024,
)
output = model.fast_generate(
    [text],
    sampling_params = sampling_params,
    lora_request = None,
)[0].outputs[0].text

output
```

Now use the LoRA we just trained with GRPO. First we save the LoRA!

```python
model.save_lora("grpo_lora")
```

Verify that the LoRA really was trained!

```python
from safetensors import safe_open

tensors = {}
with safe_open("grpo_lora/adapter_model.safetensors", framework = "pt") as f:
    # Verify that both A and B are non-zero
    for key in f.keys():
        tensor = f.get_tensor(key)
        n_zeros = (tensor == 0).sum() / tensor.numel()
        assert(n_zeros.item() != tensor.numel())
```

Now we load the LoRA and test. We test without the custom system prompt, which should not affect (or rarely affects) the original reasoning ability of the model:

```python
messages = [
    {"role": "user",   "content": "Solve (x + 2)^2 = 0"},
]

text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must be added for generation
    tokenize = False,
)
from vllm import SamplingParams
sampling_params = SamplingParams(
    temperature = 1.0,
    top_k = 50,
    max_tokens = 2048,
)
output = model.fast_generate(
    text,
    sampling_params = sampling_params,
    lora_request = model.load_lora("grpo_lora"),
)[0].outputs[0].text

output
```

Next, let us test with the system prompt, which should use the new language:

```python
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user",   "content": "Solve (x + 2)^2 = 0"},
]

text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must be added for generation
    tokenize = False,
)
from vllm import SamplingParams
sampling_params = SamplingParams(
    temperature = 1.0,
    top_k = 50,
    max_tokens = 2048,
)
output = model.fast_generate(
    text,
    sampling_params = sampling_params,
    lora_request = model.load_lora("grpo_lora"),
)[0].outputs[0].text

output
```

Let us compare the result with the system prompt but without LoRA

```python
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user",   "content": "Solve (x + 2)^2 = 0"},
]

text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True, # Must be added for generation
    tokenize = False,
)
from vllm import SamplingParams
sampling_params = SamplingParams(
    temperature = 1.0,
    top_k = 50,
    max_tokens = 2048,
)
output = model.fast_generate(
    text,
    sampling_params = sampling_params,
    lora_request = None,
)[0].outputs[0].text

output
```

Let us take 20 samples and compare the case with LoRA and the case without LoRA, to see which one uses the correct language more often

```python
sample_dataset = dataset.shuffle(seed = 3407).select(range(20))
sample_dataset
```

```python
with_lora_id_count = 0
without_lora_id_count = 0

print("在20个样本上比较使用和不使用LoRA的语言使用情况:")
print("=" * 60)

for i, sample in enumerate(sample_dataset):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": sample["prompt"][1]["content"]},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    output_with_lora = model.fast_generate(
        text,
        sampling_params=sampling_params,
        lora_request=model.load_lora("grpo_lora"),
    )[0].outputs[0].text

    output_without_lora = model.fast_generate(
        text,
        sampling_params=sampling_params,
        lora_request=None,
    )[0].outputs[0].text

    lang_with_lora = get_lang(output_with_lora)
    lang_without_lora = get_lang(output_without_lora)

    if lang_with_lora == 'id':
        with_lora_id_count += 1
    if lang_without_lora == 'id':
        without_lora_id_count += 1

    # Print progress every 5 samples
    if (i + 1) % 5 == 0:
        print(f"已处理 {i + 1}/20 个样本...") # Processed {i + 1}/20 samples...

print("\n" + "=" * 60)
print("结果:")
print(f"使用LoRA - 印尼语响应: {with_lora_id_count}/20 ({with_lora_id_count/20*100:.1f}%)")
print(f"不使用LoRA - 印尼语响应: {without_lora_id_count}/20 ({without_lora_id_count/20*100:.1f}%)")
print(f"改进: 使用LoRA增加了{with_lora_id_count - without_lora_id_count}个印尼语响应")
```

Our reasoning model is much better. It is not always correct, because we trained for only about one hour. If we extend the sequence length and train longer, it will be better!

<a name="Save"></a>
### Save as float16 format for VLLM

We also support saving directly as `float16`. Choose `merged_16bit` for float16 or `merged_4bit` for int4. We also allow the `lora` adapter as a fallback option. Use `push_to_hub_merged` to upload to your Hugging Face account! You can get your personal token at https://huggingface.co/settings/tokens.

```python
# Merge to 16 bit
if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_16bit",)
if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_16bit", token = "")

# Merge to 4 bit
if False: model.save_pretrained_merged("model", tokenizer, save_method = "merged_4bit",)
if False: model.push_to_hub_merged("hf/model", tokenizer, save_method = "merged_4bit", token = "")

# LoRA adapter only
if False:
    model.save_pretrained("model")
    tokenizer.save_pretrained("model")
if False:
    model.push_to_hub("hf/model", token = "")
    tokenizer.push_to_hub("hf/model", token = "")
```

### GGUF / llama.cpp conversion
To save as `GGUF` / `llama.cpp`, we now support it natively! We clone `llama.cpp` and save as `q8_0` by default. We allow all methods, such as `q4_k_m`. Use `save_pretrained_gguf` for local saving, and use `push_to_hub_gguf` to upload to HF.

Some supported quantization methods (the full list is on our [Wiki page](https://github.com/unslothai/unsloth/wiki#gguf-quantization-options)):
* `q8_0` - Fast conversion. High resource use, but usually acceptable.
* `q4_k_m` - Recommended. Uses Q6_K for half of the attention.wv and feed_forward.w2 tensors, and Q4_K for the rest.
* `q5_k_m` - Recommended. Uses Q6_K for half of the attention.wv and feed_forward.w2 tensors, and Q5_K for the rest.

[**New feature**] To fine-tune and export to Ollama automatically, try our [Ollama notebook](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3_(8B)-Ollama.ipynb)

```python
# Save as 8 bit Q8_0
if False: model.save_pretrained_gguf("model", tokenizer,)
# Remember to get a token at https://huggingface.co/settings/tokens!
# And change hf to your username!
if False: model.push_to_hub_gguf("hf/model", tokenizer, token = "")

# Save as 16 bit GGUF
if False: model.save_pretrained_gguf("model", tokenizer, quantization_method = "f16")
if False: model.push_to_hub_gguf("hf/model", tokenizer, quantization_method = "f16", token = "")

# Save as q4_k_m GGUF
if False: model.save_pretrained_gguf("model", tokenizer, quantization_method = "q4_k_m")
if False: model.push_to_hub_gguf("hf/model", tokenizer, quantization_method = "q4_k_m", token = "")

# Save as multiple GGUF options - much faster if you want multiple options!
if False:
    model.push_to_hub_gguf(
        "hf/model", # Change hf to your username!
        tokenizer,
        quantization_method = ["q4_k_m", "q8_0", "q5_k_m",],
        token = "",
    )
```


### Experiment record for this test

#### GRPO stage

![GRPO training run tracked in SwanLab](/images/deepseek-r1-distill-qwen/05-3.webp)
After 400 steps, the loss changes clearly.

## Tutorial summary

🎉 Congratulations! You have finished the GRPO fine-tuning tutorial for DeepSeek-R1-Distill-Qwen3-8B.

### Core concepts covered in this tutorial:

1. **GRPO fine-tuning**: use reward functions to guide the model to learn a specific output format
2. **LoRA technique**: an efficient parameter fine-tuning method that saves GPU memory and time
3. **Reward function design**: a multi-level evaluation system that judges everything from format to content
4. **Structured output**: train the model to output the reasoning process and the answer in a specific format
5. **SwanLab monitoring**: track training progress and metric changes in real time

### Skills you learned:

- ✅ Set up a GRPO training environment
- ✅ Design multi-dimensional reward functions
- ✅ Configure LoRA parameters for efficient fine-tuning
- ✅ Process a math reasoning dataset
- ✅ Monitor and analyze the training process
- ✅ Save and deploy the fine-tuned model

### Further exploration:

1. **Adjust the reward functions**: design more complex evaluation mechanisms
2. **Extend the dataset**: use a larger or different type of dataset
3. **Optimize the parameters**: try different LoRA configurations and training parameters
4. **Model evaluation**: evaluate model performance systematically on a test set
5. **Application deployment**: integrate the model into a real application

### Notes:

- This tutorial uses few training steps for demonstration. In real applications, we suggest more steps.
- You can adjust the batch size and the number of generations based on your GPU memory.
- SwanLab provides rich visualization features. We suggest you explore them deeply.

Thank you for learning! If you have any questions, please check the SwanLab experiment records or run the code again.

# Summary

Congratulations! By now you have implemented a simple RL practice session, and you have learned the concrete steps to GRPO fine-tune a large model such as Gemma3 with Unsloth. You can also feel the strong advantages of Unsloth in greatly speeding up training and significantly reducing GPU memory use. This makes complex reinforcement learning experiments possible under limited resources. If you support our work, we hope you will give us a star! That is our biggest motivation to keep updating.

# Related links

- Full runnable code: [Github](https://github.com/datawhalechina/self-llm/blob/master/models/DeepSeek-R1-Distill-Qwen/05-DeepSeek-R1-Distill-Qwen3-8B-GRPO及swanlab可视化.ipynb)
- Survey: https://arxiv.org/abs/2001.06921
- deepseek-r1: https://arxiv.org/abs/2501.12948
- Math principles: https://blog.csdn.net/weixin\_38991876/article/details/146474767
- Unsloth: https://docs.unsloth.ai/
