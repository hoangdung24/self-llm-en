---
title: "Qwen3-8B GRPO Fine-Tuning with SwanLab"
description: "Learn RL and GRPO, then GRPO fine-tune Qwen3-8B with Unsloth and track SFT and GRPO runs in SwanLab."
---

# Qwen3-8B GRPO fine-tuning and SwanLab visualization

> Learn to train your own DeepSeek-R1 style reasoning model with GRPO through Unsloth in half an hour.

# Reinforcement learning (RL)

> Like me, you probably found RL hard and unnecessary when you first met it. Why not just do SFT?
> Imagine that we do not tell the machine "when A happens do B" directly. Instead, we let the machine "explore" on its own. Through repeated "tries" and "lessons learned", it learns how to make the best decision, just like a human learns a new skill. This often gives unexpected results, and it lets the model handle more complex social scenarios and get closer to the ideal human "AI". This is the charm of reinforcement learning.

## Why do RL?

In short, reinforcement learning solves the "**Sequential Decision Making**" problem. That is, how to make the best decision in a series of steps to reach a long-term goal.

1. **Solve decision problems in complex unknown environments**:
	1. In many real scenarios, we may not know all the rules in advance, or the environment itself is very complex and changeable. For example, to teach a robot to walk on rough ground, we can hardly program all possible cases and responses by hand. Reinforcement learning lets the machine learn on its own through **interaction** with the environment. The recently popular Unitree and AgiBot robots use reinforcement learning algorithms heavily.
		
	2. Another example is Go (AlphaGo is a classic case). The board states are endless, so you cannot list all cases. RL lets the agent learn high-level play through self-play.
	
2. **Achieve real "AI"**:
	1. Traditional supervised learning (SFT) needs a lot of "labeled data". The scale is often at least in the hundreds, and it tells the model "input X matches output Y". But for many tasks, getting such perfect labeled data is very costly, or even impossible (for example, how do you label a "perfect" robot walking pose sequence, or label a wide range of product information?).
		
	2. Reinforcement learning is closer to how humans learn, through **trial and error**. Do well and you get a "reward". Do badly and you get a "punishment" (or no reward). The agent interacts with the environment and maximizes the cumulative reward to learn the best policy.
		
	3. Delayed reward problem: often the quality of an action does not show up at once. For example, in a game, the move you make now may only show as good or bad dozens of steps later. Reinforcement learning algorithms can **back-propagate** the final reward/punishment to the series of actions that led to that result, so the model learns long-term planning.
	
3. **Wide application prospects**:
	1. **Game AI**: for example, the NPCs that TEG and TiMi co-developed for Honor of Kings, and NetEase's Naraka Bladepoint voice teammates, all use reinforcement learning algorithms.
		
	2. **Robot control**: robot walking from Unitree and AgiBot, and drone flight algorithms at DJI.
		
	3. **Autonomous driving**: mainly in the decision system. Mainstream autonomous driving vendors such as momenta are also trying RL algorithms.
		
	4. **Recommender systems**: how to recommend a series of content to a user. Xiaohongshu, Kuaishou, and ByteDance all invest heavily here.
		

## What is the core idea of RL?

The core idea of reinforcement learning can be summed up as: **the agent learns an optimal policy through interaction with the environment, using the reward or punishment the environment gives, to maximize its long-term cumulative reward.**
Sounds a bit abstract? Let us break it down:

1. **Agent** 🤖:
	1. This is the learner and decision maker we want to train. It can be a robot, a game character, an autonomous driving system, and so on.
		
	2. The goal of the agent is to learn a **Policy**.
	
2. **Environment** 🌳:
	1. The outside world the agent lives in. It responds to the actions of the agent and gives feedback.
		
	2. The environment has its own **State**.
	
3. **State (S)** 📊:
	1. A description of the current environment. For example, in a robot walking task, the state can be the angle and speed of each joint. In a game, the state can be the current game screen.
		
	2. The agent decides the next action based on the current state.
	
4. **Action (A)** 🏃:
	1. The operation the agent can do in a state. For example, a robot can turn a joint, and a game character can walk forward, jump, or attack.
	
5. **Reward (R)** 🏆 / **Punishment** 💔:
	1. When the agent performs an action A in a state S and moves to a new state S′, the environment gives a scalar signal, the reward (or punishment).
		
	2. This reward signal guides the agent learning. A positive reward means the action is good. A negative reward (punishment) means the action is bad.
		
	3. **Important**: the goal of the agent is not to maximize the instant reward, but to **maximize the future cumulative reward**. For example, eating candy (instant reward) is pleasant, but if it causes tooth decay (future punishment), it may not be a good policy.
	
6. **Policy (π)** 🗺️:
	1. This is the core of agent learning. The policy defines the action the agent should take in a given state.
		
	2. It can be deterministic (in state s, always do action a), or stochastic (in state s, do action a1 with some probability and action a2 with some probability).
		
	3. In math it is usually written as π(a∣s)=P(At=a∣St=s), the probability of taking action a in state St.
	
7. **Value Function (V(s) or Q(s,a))** 💰:
	1. Besides the policy, the agent usually learns a value function.
		
	2. State value function **Vπ(s)**: the expected cumulative reward from state s, following policy π. It measures how good the current state is.
		
	3. **State-action value function** **Qπ(s,a)**: the expected cumulative reward after doing action a in state s and then following policy π. It measures how good a specific action is in the current state. This Q function (Q-value) is very important in many algorithms.
		

In short, the core idea of **reinforcement learning** is **to learn a mapping from state to action (a policy) through interaction and trial and error with the environment, to maximize the long-term cumulative reward of the agent**. It gives a strong framework for a machine to learn from experience how to make wise decisions in a complex world, like a human.

# GRPO

## What advantages does GRPO have over other RL methods?

> Common reinforcement learning methods include PPO (the earliest), DPO (the simplest), and GRPO (popularized by deepseek).

**PPO** **(Proximal Policy Optimization)**

- **Core idea**: PPO is a classic reinforcement learning algorithm. It uses the **Actor-Critic** architecture.
	

**DPO** **(Direct Preference Optimization)**

- **Core idea**: DPO gives a simpler method for human preference based LLM alignment. It finds that the reward maximization goal of RLHF can be turned into a **classification problem based directly on preference data**. It no longer needs an explicit reward model, and it does not need a complex Actor-Critic loop with online sampling.
	

**GRPO (Group Relative Policy Optimization)**

- **Core idea**: GRPO can be seen as a variant or improvement of PPO. It aims to raise training efficiency and stability, especially for large models. The work from DeepSeek brought this method attention. One core feature is that it **tries to drop or simplify the value model (Critic)**, and it estimates the advantage of an action through a "within-group relative comparison".
	
- **How it works**:
	- **SFT and reward model**: it usually still needs an SFT model as the base, and a reward model (possibly pretrained, or being optimized) to score the quality of the generated content.
		
	- **Group sampling and relative advantage estimation**:
		1. For a given input (prompt), the model generates a **group** of several candidate outputs.
			
		2. The reward model scores all the outputs in this group.
			
		3. GRPO uses the scores within the group to estimate the relative advantage of each output. For example, the average reward of all outputs in the group can be the baseline. Outputs above the average reward have a positive advantage, and outputs below have a negative advantage.
		
	- **Policy update**: update the policy network (Actor) based on this relative advantage estimate.
		1. The key point is that it may **not need a separate value network (Critic) that must be trained iteratively** to estimate state value or state-action value. This lowers complexity and compute.
	
- **Advantages**:
	- **Efficiency gain**: by dropping or simplifying the value model, it cuts memory use and compute cost. This is especially good for very large models.
		
	- **Possibly better stability**: within-group relative comparison may give a more stable learning signal.
		
	- It fits the training way of a reward model better: a reward model is usually trained by comparing paired outputs, and the GRPO within-group comparison is similar.
		

## What is the core idea of GRPO?

> You may notice that RL is often a post-training method after SFT. So can we do RL directly?

DeepSeek researchers, when they trained R1-Zero with pure reinforcement learning (RL), found an "aha moment". The model learned to re-evaluate its initial method and extend its thinking time, without any human guidance or predefined instructions.

A full GRPO flow is usually:

1. The model generates several groups of responses
	
2. Each response is scored by correctness or by some other metric from a set of reward functions (not an LLM reward model)
	
3. Compute the average score of the group
	
4. Compare each answer score with the group average score
	
5. The model is reinforced in favor of responses with higher scores
	

At first, people had to collect a lot of data to fill in the reasoning process/chain of thought. But GRPO (the algorithm DeepSeek used) or other reinforcement learning algorithms can guide the model to show reasoning ability on its own and create reasoning traces. Instead, we need to create good reward functions or verifiers. For example, if it gives the correct answer, give it 1 point. If some words are misspelled, subtract 0.1 point. And so on. We can give many functions to reward this process, which replaces the traditional LLM reward model and saves a lot of training cost and resources.

# Choosing an RL framework

## What are the common RL frameworks?

> TRL, VeRL, Unsloth, and so on

TRL (Transformer Reinforcement Learning) is a set of reinforcement learning (RL) training tools from Hugging Face, made to optimize and fine-tune large language models (such as GPT and LLaMA). It combines RL algorithms such as PPO (Proximal Policy Optimization), so developers can RL fine-tune a pretrained language model efficiently for a specific goal (such as human preference alignment or task performance gain).
VeRL is a reinforcement learning framework from ByteDance, built on TRL and optimized for large-scale distributed (ray) training. Whatever TRL can do, VeRL can do. Many company reinforcement learning frameworks are based on VeRL.

But none of these is the star of this tutorial. The star is Unsloth. Why this framework? I sum it up in these points:

1. VeRL optimizes for the distributed scenario, so it works smoothly only with 2 or more cards. This does not fit the goal of the project.
	
2. The learning cost of ray is too high for a beginner.
	
3. unsloth can RL train an 8b model on a single card with very low resource use.
	

The RL principle can be learned with very little effort. This is a double win. Let us look at Unsloth now.

## Unsloth - the best framework for learning from zero!

![Unsloth banner](/images/qwen3/10-01.webp)
**Official docs:** https://docs.unsloth.ai/
**Github:** https://github.com/unslothai/unsloth
Unsloth is a framework that stresses resource savings to the limit. Specifically, Unsloth can make the fine-tuning of large language models such as Llama-3, Mistral, Phi-4, and Gemma 2 times faster with 70% less memory, with no drop in accuracy.
The official docs are very complete, and they guide you in detail on how to train your own custom model. They cover the basics such as installing and updating Unsloth, creating a dataset, and running and deploying the model. Unsloth makes training a model such as Llama 3 locally or on platforms such as Google Colab and Kaggle extremely simple. Unsloth simplifies the whole training workflow, including model load, quantization, training, evaluation, running, saving, exporting, and integration with inference engines such as Ollama, llama.cpp, and vLLM.
Unsloth works with the teams at Hugging Face, Google, and Meta regularly to fix bugs in LLM training and models. So when you train with Unsloth or use its models, you can expect the most accurate results. Unsloth is highly customizable, so you can change the chat template or the dataset format. Unsloth also gives prebuilt scripts for vision, text-to-speech (TTS), BERT, reinforcement learning (RL), and more. Unsloth supports all training methods and all Transformer based models.

# GRPO fine-tuning Qwen3!

> Ahem, that was a bit long. Now let us get to the point.

The test environment used in this page is a single A100 with 80GB of VRAM. You can switch models of different parameter counts. In practice, 4B on 24G of VRAM is enough.
unsloth makes Qwen3(8B) fine-tuning 2 times faster, with 70% less VRAM use, and it supports 8 times longer context than all environments that use Flash Attention 2. With unsloth, the Qwen3–30B-A3B model runs comfortably in only 17.5GB of VRAM.
unsloth gives Qwen3 the Dynamic 2.0 quantization method, which gives the best performance on the 5-shot MMLU and KL divergence benchmarks. This means you can run and fine-tune a quantized Qwen3 LLM with minimal accuracy loss. unsloth also uploaded Qwen3 versions that support the native 128K context length.

## Qwen3\_8b\_GRPO.ipynb

**Install packages**

```Python
pip install unsloth==2025.3.19 vllm==0.8.2
```

**Prepare the model and set parameters**

```Python
from unsloth import FastLanguageModel
import torch

max_seq_length = 2048  # Maximum sequence length. Raise it to support longer reasoning traces
lora_rank = 32         # Rank of LoRA. A larger rank may make the model smarter, but training and inference get slower

# Load the model and tokenizer from the pretrained model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen3-8B",  # Name of the pretrained model to load (official version/offline version/unsloth version all work)
    max_seq_length=max_seq_length,        # Set the model maximum sequence length
    load_in_4bit=False,                   # Whether to load the model in 4 bit. For 16-bit LoRA training, set it to False
    fast_inference=True,                  # Whether to enable vLLM fast inference
    max_lora_rank=lora_rank,              # Set the maximum rank of LoRA
    gpu_memory_utilization=0.7,           # GPU memory utilization. If memory is not enough (OOM), lower this value
)

# Add a PEFT (Parameter-Efficient Fine-Tuning) config to the model. Here it uses LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r=lora_rank,  # Rank (r) of LoRA. Choose any number above 0. Suggested values are 8, 16, 32, 64, 128
    target_modules=[  # List of module names to apply LoRA to
        "q_proj", "k_proj", "v_proj", "o_proj",  # Query, key, value, and output projections in attention
        "gate_proj", "up_proj", "down_proj",     # Gate, up, and down projections in the feed-forward network
    ],
    lora_alpha=lora_rank * 2,  # LoRA alpha parameter. Setting it to 2 times the rank speeds up training
    use_gradient_checkpointing="unsloth",  # Whether to use gradient checkpointing. "unsloth" means the optimized version to cut VRAM use
    random_state=3407,                   # Random seed, to make the result reproducible
)
```

![Model loaded with FastLanguageModel](/images/qwen3/10-02.webp)
**Set the CoT thinking template [the path to give the model thinking ability]**

```Python
# Define the string markers that mark the model reasoning process and the final solution
reasoning_start = "<start_working_out>"     # Wraps the start of the model "thinking process"
reasoning_end   = "<end_working_out>"       # Wraps the end of the model "thinking process"
solution_start  = "<SOLUTION>"              # Wraps the start of the final solution
solution_end    = "</SOLUTION>"             # Wraps the end of the final solution

# Define the system prompt that tells the model how to organize the answer: reason first, then give the answer
system_prompt = \
f"""You are given a problem.
Think about the problem and provide your working out.
Place it between {reasoning_start} and {reasoning_end}.
Then, provide your solution between {solution_start}{solution_end}"""

# Build the chat_template template that controls how the prompt is assembled
chat_template = \
    "{% if messages[0]['role'] == 'system' %}"\
        "{{ messages[0]['content'] + eos_token }}"\  # If the first message is a system prompt, join it and add the eos marker
        "{% set loop_messages = messages[1:] %}"\     # Set the remaining messages as the loop body
    "{% else %}"\
        "{{ '{system_prompt}' + eos_token }}"\        # Otherwise, insert the default system_prompt and add eos
        "{% set loop_messages = messages %}"\
    "{% endif %}"\
    "{% for message in loop_messages %}"\             # Loop over all dialogue messages
        "{% if message['role'] == 'user' %}"\
            "{{ message['content'] }}"\               # Add the user message directly
        "{% elif message['role'] == 'assistant' %}"\
            "{{ message['content'] + eos_token }}"\   # Add eos after the assistant message
        "{% endif %}"\
    "{% endfor %}"\
    "{% if add_generation_prompt %}{{ '{reasoning_start}' }}"\  # If a generation prompt is needed, add the thinking start marker
    "{% endif %}"

# Replace the variables that exist as strings in the template with the real variable values (avoid quotes around variable names in the template)
chat_template = chat_template\
    .replace("'{system_prompt}'",   f"'{system_prompt}'")\
    .replace("'{reasoning_start}'", f"'{reasoning_start}'")

# Apply the chat_template to the tokenizer (assume this tokenizer supports chat_template)
tokenizer.chat_template = chat_template

# Simulate one tokenizer apply_chat_template run (no tokenize, only show the result)
tokenizer.apply_chat_template([
    {"role" : "user", "content" : "What is 1+1?"},
    {"role" : "assistant", "content" : f"{reasoning_start}I think it's 2.{reasoning_end}{solution_start}2{solution_end}"},
    {"role" : "user", "content" : "What is 2+2?"},
], tokenize = False, add_generation_prompt = True)
```

**Load the dataset [a math reasoning dataset is used here]**

```Python
from datasets import load_dataset
import pandas as pd
import numpy as np

dataset = load_dataset("unsloth/OpenMathReasoning-mini", split = "cot")
dataset = dataset.to_pandas()[
    ["expected_answer", "problem", "generated_solution"]
]

is_number = pd.to_numeric(pd.Series(dataset["expected_answer"]), errors = "coerce").notnull()
dataset = dataset.iloc[np.where(is_number)[0]]

dataset
```

**Process the dataset format (the usual SFT work)**

```Python
def format_dataset(x):
    # Extract the expected answer and the problem content from the input data
    expected_answer = x["expected_answer"]
    problem = x["problem"]

    # Get the reasoning content the model generated, and remove the old format tags  thinking and </think>
    thoughts = x["generated_solution"]
    thoughts = thoughts.replace(" thinking", "").replace("</think>", "")

    # Strip the newlines and spaces at both ends of the reasoning content
    thoughts = thoughts.strip()

    # Join the reasoning part and the answer part in the custom format, and insert the marker tags
    final_prompt = (
        reasoning_start + thoughts + reasoning_end +
        solution_start + expected_answer + solution_end
    )

    # Build the formatted multi-turn dialogue list, for dialogue model fine-tuning or testing
    return [
        {"role": "system",    "content": system_prompt},  # System prompt that guides the model output format
        {"role": "user",      "content": problem},        # The question the user input
        {"role": "assistant", "content": final_prompt},   # The model reply, with the reasoning process and the answer
    ]

# Apply the format function to the whole dataset by row, and generate the Messages field for dialogue fine-tuning
dataset["Messages"] = dataset.apply(format_dataset, axis=1)

tokenizer.apply_chat_template(dataset["Messages"][0], tokenize = False)

dataset["N"] = dataset["Messages"].apply(lambda x: len(tokenizer.apply_chat_template(x)))

dataset = dataset.loc[dataset["N"] <= max_seq_length/2].copy()
dataset.shape

from datasets import Dataset

dataset["text"] = tokenizer.apply_chat_template(dataset["Messages"].values.tolist(), tokenize = False)
dataset = Dataset.from_pandas(dataset)
dataset
```

**Do SFT first**

```Python
from trl import SFTTrainer, SFTConfig

# Create a supervised fine-tuning trainer instance
trainer = SFTTrainer(
    model = model,                 # Pretrained model (such as LLaMA, Qwen, Mistral)
    tokenizer = tokenizer,         # Tokenizer that matches the model. It must support chat_template
    train_dataset = dataset,       # Training dataset. It must have a "text" field

    # Training parameter config
    args = SFTConfig(
        dataset_text_field = "text",               # Name of the field used as training input in the dataset (usually "text")
        per_device_train_batch_size = 1,           # Batch size on each GPU
        gradient_accumulation_steps = 1,           # Gradient accumulation steps (total effective batch_size = the two above multiplied)

        warmup_steps = 5,                          # Learning rate warmup steps, to avoid too fast a drop at the start
        num_train_epochs = 2,                      # Training epoch count

        learning_rate = 2e-4,                      # Initial learning rate (for long training, 2e-5 ~ 5e-5 is suggested)
        logging_steps = 5,                         # Print a log (loss and so on) every 5 steps

        optim = "adamw_8bit",                      # Use the 8-bit AdamW optimizer (needs bitsandbytes support)
        weight_decay = 0.01,                       # Weight decay, to prevent overfitting
        lr_scheduler_type = "linear",              # Linear learning rate decay

        seed = 3407,                               # Fixed random seed, to make the experiment repeatable

        report_to = "none",                        # Do not report the training log to tools such as WandB (change to "wandb" to enable)
    ),
)

trainer.train()
```

**SFT stage output**
![SFT stage output](/images/qwen3/10-03.webp)

```Python
# Build the input prompt, taking the first two messages (usually system + user)
text = tokenizer.apply_chat_template(
    dataset[0]["Messages"][:2],       # Input the first two messages: the prompt made of system and user
    tokenize = False,                 # Do not tokenize. Return a plain text string
    add_generation_prompt = True,     # Add a reasoning start marker at the end (such as <start_working_out>)
)

# Use the TextStreamer streaming tool from transformers to print the generated content in real time
from transformers import TextStreamer
_ = model.generate(
    **tokenizer(text, return_tensors = "pt").to("cuda"),   # Encode the text and move it to the GPU
    temperature = 0,                # Use greedy decoding (temperature near 0)
    max_new_tokens = 1024,         # Limit the generated token count
    streamer = TextStreamer(tokenizer, skip_prompt = False),  # Print the generation result in real time
)

# Clean up memory, to prevent a VRAM leak
del dataset
torch.cuda.empty_cache()
import gc
gc.collect()

# Load a math fine-tuning dataset (DAPO-Math-17k on the HuggingFace hub)
from datasets import load_dataset
dataset = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split = "train")
dataset

# Look at the prompt and solution fields of one sample
dataset[0]["prompt"]
dataset[0]["solution"]

# Answer extraction function (customizable. Here it returns the input as is for now)
def extract_hash_answer(text):
    # You can enable the code below to handle answers separated by "####"
    # if "####" not in text: return None
    # return text.split("####")[1].strip()
    return text
extract_hash_answer(dataset[0]["solution"])

# Turn the raw data format into messages format, to fit the format SFTTrainer needs
dataset = dataset.map(lambda x: {
    "prompt": [  # Turn the system prompt and the user input into message format
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": x["prompt"]},
    ],
    "answer": extract_hash_answer(x["solution"]),  # Process the answer part
})
dataset[0]

# ========================
# Regex matcher to extract the answer part of the generated text
# ========================

import re

# Build a match of the ending tag "</SOLUTION>" and an optional eos_token (such as <|endoftext|>)
solution_end_regex = r"</SOLUTION>[\s]{0,}" + \
    "(?:" + re.escape(tokenizer.eos_token) + ")?"

# Build the full match template, to extract the answer part of the reasoning result
match_format = re.compile(
    rf"{reasoning_end}.*?"\                   # Match the reasoning end tag and the content after it (non-greedy)
    rf"{solution_start}(.+?){solution_end_regex}"\  # Extract the content between <SOLUTION> and </SOLUTION>
    rf"[\s]{{0,}}$",                          # Match the trailing whitespace
    flags = re.MULTILINE | re.DOTALL         # Multiline match + dot matches newlines
)

# Example: verify that the format match extracts the solution part correctly
match_format.findall(
    "<start_working_out>Let me think!<end_working_out>"\
    f"<SOLUTION>  2  </SOLUTION>\n\n",
)
# The output should be: ["2"]
```

![Regex format match output](/images/qwen3/10-04.webp)
**Reward function part**

```Python
def match_format_exactly(completions, **kwargs):
    scores = []  # Holds the score of each completion

    for completion in completions:
        score = 0
        response = completion[0]["content"]  # Get the model output content (assume it is the first assistant reply in the messages list)

        # If the output content matches the set format (that is, it has the full <start_working_out>...<SOLUTION>... tag structure)
        if match_format.search(response) is not None:
            score += 3.0  # A successful match gives 3 points (to reward a correctly formatted output)

        scores.append(score)  # Save the score of this completion

    return scores  # Return the format match score list of all completions
```

```Python
def match_format_approximately(completions, **kwargs):
    scores = []  # Holds the approximate format match score of each completion

    for completion in completions:
        score = 0
        response = completion[0]["content"]  # Get the text content of this generation result

        # This function does not match the whole template exactly. It checks that each key tag appears exactly once
        # The scoring rule is (each key tag that appears once adds 0.5 points; one that appears several times or is missing subtracts 1 point):

        # <start_working_out> needs no check, because it is usually already in the prompt, so no extra reward

        score += 0.5 if response.count(reasoning_end)   == 1 else -1.0  # Check <end_working_out>
        score += 0.5 if response.count(solution_start)  == 1 else -1.0  # Check <SOLUTION>
        score += 0.5 if response.count(solution_end)    == 1 else -1.0  # Check </SOLUTION>

        scores.append(score)  # Save the score result of this completion

    return scores  # Return the score result list of all samples
```

```Python
def check_answer(prompts, completions, answer, **kwargs):
    # Get the original question (usually the content of the last user message in prompts)
    question = prompts[0][-1]["content"]

    # Extract the generation result of each completion (assume it is the first assistant reply)
    responses = [completion[0]["content"] for completion in completions]

    # Extract the answer inside the <SOLUTION> tag from each response (with regex match)
    extracted_responses = [
        guess.group(1)  # If the match succeeds, take group(1) in the parentheses
        if (guess := match_format.search(r)) is not None else None  # Otherwise None
        for r in responses
    ]

    scores = []  # Holds the score result of each sample
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0
        if guess is None:
            scores.append(-2.0)  # If the answer was not extracted, subtract points directly
            continue

        # An exact match of the correct answer gives 5 points
        if guess == true_answer:
            score += 5.0

        # If it matches after stripping spaces, give a bit less (3.5 points)
        elif guess.strip() == true_answer.strip():
            score += 3.5

        # Otherwise, try an "approximate number" match
        else:
            try:
                ratio = float(guess) / float(true_answer)  # Convert to float and compute the ratio
                if   ratio >= 0.9 and ratio <= 1.1:
                    score += 2.0  # Error within ±10%
                elif ratio >= 0.8 and ratio <= 1.2:
                    score += 1.5  # Error within ±20%
                else:
                    score -= 2.5  # Error too large, subtract points
            except:
                score -= 4.5  # Cannot convert to a number (such as text or units), heavy subtraction

        scores.append(score)  # Record the score of the current sample

    return scores  # Return the score of each completion
```

```Python
match_numbers = re.compile(
    solution_start + r".*?[\s]{0,}([-]?[\d\.\,]{1,})",
    flags = re.MULTILINE | re.DOTALL
)
print(match_numbers.findall("<SOLUTION>  0.34  </SOLUTION>"))
print(match_numbers.findall("<SOLUTION>  123,456  </SOLUTION>"))
print(match_numbers.findall("<SOLUTION>  -0.234  </SOLUTION>"))
print(match_numbers.findall("<SOLUTION>17</SOLUTION>"))
```

```Python
# Global print control variable. Print a log every N steps (to view some output when debugging)
global PRINTED_TIMES
PRINTED_TIMES = 0  # Current print count

global PRINT_EVERY_STEPS
PRINT_EVERY_STEPS = 5  # Print every how many steps

# Number match function: extract numbers from the generation result and compare with the correct answer
def check_numbers(prompts, completions, answer, **kwargs):
    # Get the question text (usually the last user message in prompts)
    question = prompts[0][-1]["content"]

    # Extract the text content the model generated (assume each completion is a message list, take the first)
    responses = [completion[0]["content"] for completion in completions]

    # Extract numbers with the match_numbers regex
    extracted_responses = [
        guess.group(1)
        if (guess := match_numbers.search(r)) is not None else None \
        for r in responses
    ]

    scores = []  # Holds the score result

    # Control the print of debug info (print every N times, to view the sample match result)
    global PRINTED_TIMES
    global PRINT_EVERY_STEPS
    if PRINTED_TIMES % PRINT_EVERY_STEPS == 0:
        print(
            '*'*20 + f"Question:\n{question}",  # Print the question
            f"\nAnswer:\n{answer[0]}",           # Print the reference answer
            f"\nResponse:\n{responses[0]}",      # Print the model output
            f"\nExtracted:\n{extracted_responses[0]}"  # Print the extracted result
        )
    PRINTED_TIMES += 1  # Raise the print count

    # Core scoring logic
    for guess, true_answer in zip(extracted_responses, answer):
        if guess is None:
            scores.append(-2.5)  # No number extracted, subtract points directly
            continue

        try:
            # Strip spaces and convert to float; guess first drops the thousands separators (such as 123,456)
            true_answer = float(true_answer.strip())
            guess = float(guess.strip().replace(",", ""))

            # If the numbers match exactly, score 3.5; otherwise subtract points
            scores.append(3.5 if guess == true_answer else -1.5)

        except:
            scores.append(0)  # Parse failure gives no score and subtracts none
            continue

    return scores  # Return the score list of all samples
```

```Python
# For each sample in the dataset, apply the tokenizer chat template and tokenize
tokenized = dataset.map(
    lambda x: {
        "tokens": tokenizer.apply_chat_template(
            x["prompt"],                        # Input is the prompt field, the message list [{"role": ..., "content": ...}, ...]
            add_generation_prompt=True,         # Add a generation prompt marker (such as <start_working_out>), for instruct-style generation tasks
            tokenize=True                       # Return a token id list, not a string
        )
    },
    batched=True,  # Enable batching, to raise map efficiency
)

# Print the decoded result of the first sample (convert from token id back to string), to verify the template and tokenization
print(tokenizer.decode(tokenized[0]["tokens"]))

# Add a token sequence length field "L" to each sample, for later length distribution analysis
tokenized = tokenized.map(lambda x: {"L": len(x["tokens"])})

import numpy as np
# Compute the 90% quantile of the token length, as the training maximum token limit (to prevent extreme long samples from causing OOM)
maximum_length = int(np.quantile(tokenized["L"], 0.9))
print("Max Length = ", maximum_length)

# Filter out the samples whose token length goes above the maximum length threshold, and keep only the shorter 90% of samples
dataset = dataset.select(
    np.where(np.array(tokenized["L"]) <= maximum_length)[0]
)

# Delete the intermediate variable tokenized, to free memory
del tokenized
```

**GRPO part**

```Python
# Compute the prompt length limit (add 1 as a safety measure, to prevent boundary problems)
max_prompt_length = maximum_length + 1  # +1 avoids a wrong cut when max_length truncates
max_completion_length = max_seq_length - max_prompt_length  # The rest of the tokens for generation

# Configure the vLLM sampling parameters (to generate training samples)
from vllm import SamplingParams
vllm_sampling_params = SamplingParams(
    min_p = 0.1,                    # The truncation lower bound of nucleus sampling
    top_p = 1.0,                    # The upper bound of nucleus sampling (top-p sampling)
    top_k = -1,                     # Do not enable top-k truncation (-1 means off)
    seed = 3407,                    # Fixed random seed, to make the generation result reproducible
    stop = [tokenizer.eos_token],   # Generation stop marker (usually <|endoftext|>)
    include_stop_str_in_output = True,  # Whether to include the stop token in the output
)
# Configure the GRPO (Generalized Reinforcement Preference Optimization) training parameters
from trl import GRPOConfig, GRPOTrainer
training_args = GRPOConfig(
    vllm_sampling_params = vllm_sampling_params,  # Sampling policy used to generate completions
    temperature = 1.0,               # Control the generation diversity (usually 0.7 ~ 1.0)
    learning_rate = 5e-6,            # Training learning rate (small, to keep convergence stable)
    weight_decay = 0.01,             # Weight decay, to prevent overfitting
    warmup_ratio = 0.1,              # The ratio of warmup steps to total training steps (usually 0.05 ~ 0.1)
    lr_scheduler_type = "linear",    # The learning rate schedule is linear decay
    optim = "adamw_8bit",            # Use the 8bit AdamW optimizer from bitsandbytes (saves VRAM)

    logging_steps = 1,               # Print a log at every step (good for debug)
    per_device_train_batch_size = 1, # Batch size on each GPU
    gradient_accumulation_steps = 1, # Gradient accumulation steps (set to 4 for an effective batch size of 4, for smoother training)

    num_generations = 4,             # How many responses to generate for each prompt (more is better, but memory use is higher)
    max_prompt_length = max_prompt_length,         # Maximum prompt token length (computed above)
    max_completion_length = max_completion_length, # Maximum answer token length (to keep the total length within the model limit)

    # num_train_epochs = 1,          # Optional parameter: training epoch count. Set to 1 for a full training run
    max_steps = 100,                 # Maximum training steps (good for debug. Raise it for a real training run)
    save_steps = 100,                # Save the model every 100 steps (you can skip saving for a short run)

    report_to = "none",              # Do not upload the training log (set to "wandb" to use a visualization tool)
    output_dir = "outputs",          # Model output path
```

```Python
# Create a GRPOTrainer instance, for RL style preference optimization training (Generalized RPO)
trainer = GRPOTrainer(
    model = model,  # The language model to train (must support the causal LM format, such as GPT, LLaMA)

    processing_class = tokenizer,  # Tokenizer for prompt generation and response decoding (must support chat_template)

    reward_funcs = [  # Custom reward function list, to compute the score of each sample
        match_format_exactly,       # Check whether it matches the <start_working_out>...<SOLUTION> format strictly. A match scores high
        match_format_approximately, # Check whether it roughly has the format tags. Looser scoring
        check_answer,               # Compare with the reference answer: exact match, fuzzy match, approximate number match
        check_numbers,              # Extract numbers for comparison (for math problems)
    ],

    args = training_args,  # Training parameter config (uses the GRPOConfig object defined above)

    train_dataset = dataset,  # The dataset actually used for training

    # Optional: to enable training + validation evaluation, replace with the config below
    # train_dataset = new_dataset["train"],
    # eval_dataset = new_dataset["test"],
)
```

![GRPO training start](/images/qwen3/10-05.webp)
**Call the model after training**

```Python
# Step 1: build the initial input and generate output (without loading LoRA)
text = "What is the sqrt of 101?"

from vllm import SamplingParams

# Set the generation parameters (moderately random, limited length)
sampling_params = SamplingParams(
    temperature = 1.0,
    top_k = 50,
    max_tokens = 1024,
)

# Fast inference with the base model (no LoRA loaded)
output = model.fast_generate(
    [text],  # Input is a single text
    sampling_params=sampling_params,
    lora_request=None,  # Do not load any LoRA weights
)[0].outputs[0].text

print("Original model output:\n", output)

# Step 2: save the LoRA weights from GRPO fine-tuning
model.save_lora("grpo_saved_lora")

# Step 3: check that the saved safetensors weights are not all zero
from safetensors import safe_open

with safe_open("grpo_saved_lora/adapter_model.safetensors", framework="pt") as f:
    for key in f.keys():
        tensor = f.get_tensor(key)
        n_zeros = (tensor == 0).sum() / tensor.numel()
        assert n_zeros.item() != 1.0, f"Tensor {key} is entirely zero!"

print("LoRA weights saved and verified.")

# Step 4: build the message format input and apply the tokenizer chat_template
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": "What is the sqrt of 101?"},
]

# Build the dialogue style text input, for instruct-style inference
text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,  # Add the reasoning start marker
    tokenize=False               # Return a string instead of token ids
)

# Step 5: load the fine-tuned LoRA and generate output
sampling_params = SamplingParams(
    temperature=1.0,
    top_k=50,
    max_tokens=2048,
)

# Load LoRA and run inference
output = model.fast_generate(
    text,
    sampling_params=sampling_params,
    lora_request=model.load_lora("grpo_saved_lora"),  # Load the GRPO fine-tuned weights
)[0].outputs[0].text

print("GRPO-tuned model output:\n", output)
```

**Save the model**

```Python
# Merge into 16bit weights and save locally (for full precision deployment)
if False:
    model.save_pretrained_merged("model", tokenizer, save_method="merged_16bit")
# Merge into 16bit weights and upload to HuggingFace Hub (token required)
if False:
    model.push_to_hub_merged("hf/model", tokenizer, save_method="merged_16bit", token="")
# Merge into 4bit quantized weights and save locally (for deployment that saves VRAM, such as QLoRA inference)
if False:
    model.save_pretrained_merged("model", tokenizer, save_method="merged_4bit")
# Merge into 4bit quantized weights and upload to HuggingFace Hub (token required)
if False:
    model.push_to_hub_merged("hf/model", tokenizer, save_method="merged_4bit", token="")
# Save only the LoRA Adapter parameters (to upload only the fine-tuned part, to save space or for PEFT load)
if False:
    model.save_pretrained_merged("model", tokenizer, save_method="lora")
# Upload only the LoRA Adapter parameters to HuggingFace Hub (token required)
if False:
    model.push_to_hub_merged("hf/model", tokenizer, save_method="lora", token="")
```

```Python
# Save as 8bit Q8_0 GGUF format (for GGUF quantized model inference, such as llama.cpp)
if False:
    model.save_pretrained_gguf("model", tokenizer)
# Upload the Q8_0 quantized model to HuggingFace Hub
# Go to https://huggingface.co/settings/tokens to get an access token
# and replace "hf" with your user name
if False:
    model.push_to_hub_gguf("hf/model", tokenizer, token="")
# Save as 16bit GGUF format (the unquantized version. It keeps full precision, for precision sensitive tasks)
if False:
    model.save_pretrained_gguf("model", tokenizer, quantization_method="f16")
# Upload the 16bit GGUF model to HuggingFace Hub
if False:
    model.push_to_hub_gguf("hf/model", tokenizer, quantization_method="f16", token="")
# Save as q4_k_m (4bit K-type) GGUF format, for a balance between inference efficiency and precision
if False:
    model.save_pretrained_gguf("model", tokenizer, quantization_method="q4_k_m")
# Upload the q4_k_m model to HuggingFace Hub
if False:
    model.push_to_hub_gguf("hf/model", tokenizer, quantization_method="q4_k_m", token="")
# Upload several GGUF format versions at once. It is faster (good for deploying several precision versions)
if False:
    model.push_to_hub_gguf(
        "hf/model",  # Replace "hf" with your HuggingFace user name
        tokenizer,
        quantization_method=["q4_k_m", "q8_0", "q5_k_m"],  # Adjust the formats as needed
        token=""
    )
```

## Swanlab

![SwanLab overview](/images/qwen3/10-06.webp)

> ++[SwanLab](https://github.com/swanhubx/swanlab)++ is an open-source model training logging tool for AI researchers. It gives training visualization, automatic logging, hyperparameter logging, experiment comparison, and multi-person collaboration. On `SwanLab`, a researcher can find training problems from clear visual charts, compare several experiments for research ideas, and share an online link and run multi-person training based on an organization. This breaks down team communication barriers.

### Why log training?

Compared with software development, model training is more like experimental science. Behind a high-quality model there are often thousands of experiments. A researcher tries, logs, and compares again and again, and builds experience, to find the best model structure, hyperparameters, and data ratio. In all of this, how to log and compare well is critical to research efficiency.

### Where to use it?

First register an account on the ++[SwanLab site](https://swanlab.cn/)++, then at the SFT and GRPO training init stage choose

```Python
from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    args = SFTConfig(
        dataset_text_field = "text",
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 1, 
        warmup_steps = 5,
        num_train_epochs = 2,
        learning_rate = 2e-4, 
        logging_steps = 5,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        report_to = "swanlab", # Change this to swanlab
    ),
)
```

```Python
max_prompt_length = maximum_length + 1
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
    num_generations = 4, # Decrease if out of memory
    max_prompt_length = max_prompt_length,
    max_completion_length = max_completion_length,
    # num_train_epochs = 1, # Set to 1 for a full training run
    max_steps = 100,
    save_steps = 100,
    report_to = "swanlab", # Change this to swanlab
    output_dir = "outputs",

    # You can choose training + evaluation
    # fp16_full_eval = True,
    # per_device_eval_batch_size = 4,
    # eval_accumulation_steps = 1,
    # eval_strategy = "steps",
    # eval_steps = 1,
)
```

### The experiment log for this test

#### SFT stage

![SFT stage run log](/images/qwen3/10-07.webp)

#### GRPO stage

![GRPO stage run log](/images/qwen3/10-08.webp)
After 400 steps the loss changes clearly.

# Summary

Congratulations! At this point you have a first simple RL practice. You learned the concrete steps to GRPO fine-tune a large model such as Qwen3 with Unsloth. You also saw the strong Unsloth advantage in training speed and lower VRAM use, which makes complex reinforcement learning experiments possible with limited resources. If you support our work, please give us a star. That is our biggest motivation to keep updating.

# Related links

- Full runnable code: [Github](https://github.com/datawhalechina/self-llm/blob/master/models/Qwen3/10-Qwen3_8B_GRPO.ipynb)
- Survey: https://arxiv.org/abs/2001.06921
- deepseek-r1: https://arxiv.org/abs/2501.12948
- Math principle: https://blog.csdn.net/weixin\_38991876/article/details/146474767
- Unsloth: https://docs.unsloth.ai/
