---
title: "Gemma 3 4b-it GRPO Fine-Tuning with SwanLab"
description: "Fine-tune Gemma 3 4b-it with GRPO in Unsloth on the GSM8K dataset, design reward functions, and track training in SwanLab."
---

> Enough talk. Let us start straight away.

The test environment for this page is a single A100 with 80GB of VRAM. You can switch to models of different sizes as needed. In our test, 4B with 24G of VRAM is enough.
The framework used is Unsloth.
![Unsloth logo](/images/gemma3/06-01.webp)
Unsloth is a framework that emphasizes resource saving very strongly. It pushes all resource saving to the limit. In specific terms, Unsloth can speed up fine-tuning of large language models such as Llama-3, Mistral, Phi-4, and Gemma by 2 times and reduce memory usage by 70%, with no drop in accuracy.
The official documentation is very complete. It explains in detail how to train your own custom model. It covers the basics, including installing and updating Unsloth, creating datasets, and running and deploying models. Unsloth makes it very easy to train a model such as Llama 3 locally or on platforms such as Google Colab and Kaggle. Unsloth simplifies the whole training workflow, including model loading, quantization, training, evaluation, running, saving, exporting, and integration with inference engines such as Ollama, llama.cpp, and vLLM.
Unsloth works with the teams at Hugging Face, Google, and Meta regularly to fix bugs in LLM training and models. So when you train with Unsloth or use its models, you can expect the most accurate results. Unsloth is highly customizable. It lets you change things such as the chat template or the dataset format. Unsloth also provides prebuilt scripts for vision, text to speech (TTS), BERT, reinforcement learning (RL), and more. In addition, Unsloth supports all training methods and all Transformer based models.

Unsloth makes Gemma3 (4B) fine-tuning 2 times faster, reduces VRAM usage by 70%, and supports a context length 8 times longer than all environments that use Flash Attention 2. With Unsloth, the Gemma3-4B model runs comfortably in an environment with only 24GB of VRAM.
Unsloth provides a Dynamic 2.0 quantization method for Gemma3. It gives the best performance in the 5-shot MMLU and KL divergence benchmarks. This means you can run and fine-tune a quantized Gemma3 LLM while keeping the accuracy loss to a minimum. Unsloth also uploaded a Gemma3 version that supports the native long context.

## Tutorial overview

This tutorial guides you through **GRPO (Group Relative Policy Optimization) fine-tuning of the Gemma3-4B model**. This is an advanced reinforcement learning technique, made specifically to improve the performance of large language models on specific tasks.

### What is GRPO?

GRPO (Group Relative Policy Optimization) is a reinforcement learning optimization technique. It designs several reward functions to evaluate different aspects of the model output, and so it guides the model to learn the expected behavior pattern. In math reasoning tasks, GRPO helps the model to:

- Learn to output answers in a specific format
- Improve the logic of the reasoning process
- Increase the accuracy of answers
- Improve the structure of the output

### What this tutorial covers

1. **Environment setup**: install Unsloth and the related dependencies
2. **Model loading**: load the Gemma3-4B pretrained model
3. **LoRA configuration**: set up efficient parameter fine-tuning
4. **Data processing**: process the GSM8K math reasoning dataset
5. **Format design**: define the structured output format
6. **Reward functions**: design a multi-dimensional evaluation system
7. **GRPO training**: run the reinforcement learning fine-tuning
8. **Result check**: test the fine-tuned model
9. **Model saving**: save the training results
10. **Visualization monitoring**: track the training process with SwanLab


## Step 1: Install the required dependency packages

**Install the packages**

```Python
# pip install --no-deps unsloth vllm==0.8.5.post1
```

## Step 2: Load the pretrained model and tokenizer

**Prepare the model and set the parameters**

```Python
# Import the necessary libraries
from unsloth import FastModel  # Unsloth's fast model loading interface
import torch  # The PyTorch deep learning framework

# Set the maximum sequence length
# This parameter decides the maximum text length the model can process (in token units)
max_seq_length = 1024

# Load the pretrained model and tokenizer
# Here we load the instruction fine-tuned version of Gemma3-4B
model, tokenizer = FastModel.from_pretrained(
    model_name = "google/gemma-3-4b-it",  # Model path
    max_seq_length = max_seq_length,  # Maximum sequence length
    load_in_4bit = False,   # Do not use 4-bit quantization, keep the precision
    load_in_8bit = False,   # Do not use 8-bit quantization, keep the precision
    full_finetuning = False,  # Use LoRA fine-tuning, do not do full parameter fine-tuning
)
```

## Step 3: Configure LoRA (Low-Rank Adaptation)

```Python
# Configure the LoRA (Low-Rank Adaptation) parameters
# Convert the base model into a PEFT (Parameter Efficient Fine-Tuning) model
model = FastModel.get_peft_model(
    model,
    # Layer configuration: decide which layers join the fine-tuning
    finetune_vision_layers     = False, # Turn off vision layer fine-tuning (text task only)
    finetune_language_layers   = True,  # Turn on language layer fine-tuning (required)
    finetune_attention_modules = True,  # Turn on attention module fine-tuning (very important for GRPO)
    finetune_mlp_modules       = True,  # Turn on MLP module fine-tuning (recommended to keep on)

    # LoRA core parameters
    r = 8,              # LoRA rank: controls the size of the adaptation layer. A larger value gives higher precision but may overfit.
    lora_alpha = 8,     # LoRA scaling factor: recommended to set to the value of r or slightly larger
    lora_dropout = 0,   # LoRA dropout rate: prevents overfitting. Here it is set to 0.
    bias = "none",      # Bias setting: do not train the bias terms
    random_state = 3407, # Random seed: makes sure the results are reproducible
)
```

## Step 4: Load and explore the GSM8K dataset

**Set the CoT thinking template [the necessary path to give the model thinking ability]**

```Python
# Load the GSM8K dataset
from datasets import load_dataset

# Load the training set of the GSM8K dataset from the local path
# GSM8K is a dataset that contains primary school math reasoning problems
dataset = load_dataset("openai/gsm8k", "main", split = "train")

# View basic dataset information
print(f"Dataset size: {len(dataset)} records")
print(f"Dataset features: {dataset.features}")
dataset
```

```Python
# Define a function to extract the final answer
# In the GSM8K dataset, the final answer is after the #### symbol
def extract_hash_answer(text):
    """
    Extract the final numeric answer from a GSM8K answer
    
    Args:
        text (str): the full text that contains the reasoning process and the final answer
    
    Returns:
        str or None: the extracted final answer, or None if there is no #### marker
    """
    if "####" not in text: 
        return None
    # Split the text, take the part after #### and remove the spaces
    return text.split("####")[1].strip()

# Test the extraction function
final_answer = extract_hash_answer(dataset[0]["answer"])
print(f"Extracted final answer: {final_answer}")

# Verify the extraction result
final_answer
```

## Step 5: Design the output format and the system prompt

```Python
# Define the marker symbols of the output format
# These markers help us identify and evaluate the different parts of the model output
reasoning_start = "<start_working_out>"  # Marker for the start of the reasoning process
reasoning_end   = "<end_working_out>"    # Marker for the end of the reasoning process
solution_start = "<SOLUTION>"            # Marker for the start of the final answer
solution_end = "</SOLUTION>"             # Marker for the end of the final answer

# Create the system prompt
# This prompt guides the model to output the answer in the format we expect
system_prompt = f"""You are given a problem.
Think about the problem and provide your working out.
Place it between {reasoning_start} and {reasoning_end}.
Then, provide your solution between {solution_start}{solution_end}"""

print("System prompt content:")
print(system_prompt)
print("\nThis prompt tells the model to:")
print("1. Think about the problem")
print("2. Put the reasoning process between the specified markers")
print("3. Put the final answer between the SOLUTION markers")

system_prompt
```

**Load the dataset [here we use a math reasoning dataset]**

## Step 6: Convert the dataset format

```Python
# Convert the dataset format
# Convert the raw data into a conversation format, convenient for model training
dataset = dataset.map(lambda x: {
    # Build the conversation prompt, which contains the system prompt and the user question
    "prompt" : [
        {"role": "system", "content": system_prompt},  # System message: guides the output format
        {"role": "user",   "content": x["question"]},  # User message: the specific math question
    ],
    # Extract the reference answer, used for the later reward calculation
    "answer": extract_hash_answer(x["answer"]),
})

print("Example of the converted data format:")
print("1. prompt contains the system prompt and the user question")
print("2. answer is the extracted numeric answer")
print(f"3. The dataset size stays the same: {len(dataset)} records")

# View the first converted sample
dataset[0]
```

## Step 7: Design the reward function system

**Reward function part**

The core of GRPO is to guide model learning with reward functions. We design 4 reward functions to evaluate different aspects of the model output:

### 7.1 First define the regular expressions that match the expected format

```Python
# Import the regular expression library
import re

# Define the regular expression that matches the expected output format
# This regular expression makes sure that the model output contains all the required markers in the correct order
match_format = re.compile(
    rf"^[\s]{{0,}}"      # Any number of whitespace characters can appear at the start
    rf"{reasoning_start}.+?{reasoning_end}.*?"  # The reasoning process part (non-greedy match)
    rf"{solution_start}(.+?){solution_end}"     # The solution part (the capture group gets the answer)
    rf"[\s]{{0,}}$",     # Any number of whitespace characters can appear at the end
    flags = re.MULTILINE | re.DOTALL  # Multi-line mode, . matches newline characters
)

print("Regular expression explanation:")
print("1. Matches the reasoning process from <start_working_out> to <end_working_out>")
print("2. Matches the final answer from <SOLUTION> to </SOLUTION>")
print("3. Captures the content inside the SOLUTION markers as the answer")
print("4. Allows whitespace characters before and after")
```

### 7.2 Reward function 1: exact format match

```Python
def match_format_exactly(completions, **kwargs):
    """
    Reward function 1: check whether the output follows the specified format strictly
    
    Args:
        completions: the list of completed texts generated by the model
        **kwargs: other parameters (unused)
    
    Returns:
        list: the list of reward scores for each completed text
    """
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        
        # If the output matches the expected format exactly, give a high reward
        if match_format.search(response) is not None: 
            score += 3.0
            
        scores.append(score)
    
    return scores

print("Reward function 1 explanation:")
print("- Checks whether the output contains the full reasoning process and solution format")
print("- Correct format: +3.0 points")
print("- Incorrect format: 0 points")
```

### 7.3 Reward function 2: approximate format match

```Python
def match_format_approximately(completions, **kwargs):
    """
    Reward function 2: check the number of occurrences of the format markers
    
    This function is looser. It checks whether each format marker occurs exactly 1 time.
    If a marker occurs 1 time, it gets a reward. If it occurs 0 times or many times, it is penalized.
    
    Args:
        completions: the list of completed texts generated by the model
        **kwargs: other parameters (unused)
    
    Returns:
        list: the list of reward scores for each completed text
    """
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        
        # Check the number of occurrences of each marker. Ideally each marker occurs exactly 1 time.
        score += 0.5 if response.count(reasoning_start) == 1 else -0.5
        score += 0.5 if response.count(reasoning_end)   == 1 else -0.5
        score += 0.5 if response.count(solution_start)  == 1 else -0.5
        score += 0.5 if response.count(solution_end)    == 1 else -0.5
        
        scores.append(score)
    return scores

print("Reward function 2 explanation:")
print("- Checks the number of occurrences of each format marker")
print("- Each marker occurs 1 time: +0.5 points")
print("- Each marker occurs 0 times or many times: -0.5 points")
print("- Total score range: -2.0 to +2.0")
```

### 7.4 Reward function 3: answer correctness check

```Python
def check_answer(prompts, completions, answer, **kwargs):
    """
    Reward function 3: check the correctness of the answer
    
    This function implements a multi-level answer evaluation mechanism, from strict match to approximate match.
    
    Args:
        prompts: the list of input prompts
        completions: the list of completed texts generated by the model
        answer: the list of reference answers
        **kwargs: other parameters
    
    Returns:
        list: the list of reward scores for each completed text
    """
    question = prompts[0][-1]["content"]
    responses = [completion[0]["content"] for completion in completions]

    # Extract the answer from the model output
    extracted_responses = [
        guess.group(1)
        if (guess := match_format.search(r)) is not None else None \
        for r in responses
    ]

    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0
        
        # If the answer cannot be extracted, the score is 0
        if guess is None:
            scores.append(0)
            continue
            
        # Exact match: highest reward
        if guess == true_answer:
            score += 3.0
        # Match after removing spaces: high reward
        elif guess.strip() == true_answer.strip():
            score += 1.5
        else:
            # Numeric closeness check: for numeric answers, allow some error
            try:
                ratio = float(guess) / float(true_answer)
                if   ratio >= 0.9 and ratio <= 1.1:    # Within 10% error
                    score += 0.5
                elif ratio >= 0.8 and ratio <= 1.2:    # Within 20% error
                    score += 0.25
                else: 
                    score -= 1.0 # Penalty for a wrong answer
            except:
                score -= 0.5 # Penalty when the value cannot be converted to a number
                
        scores.append(score)
    return scores

print("Reward function 3 explanation:")
print("- Exact match: +3.0 points")
print("- Match after removing spaces: +1.5 points")
print("- Within 10% error: +0.5 points")
print("- Within 20% error: +0.25 points")
print("- Wrong answer: -1.0 points")
print("- Cannot parse: -0.5 points")
```

### 7.5 Reward function 4: number extraction check

```Python
# Define the regular expression used to extract numbers
# This regular expression is made to extract numbers from the SOLUTION markers
match_numbers = re.compile(
    rf"{solution_start}.*?([\d\.]{{1,}})",  # Match the number inside the SOLUTION markers (including decimals)
    flags = re.MULTILINE | re.DOTALL        # Multi-line mode
)

# Test the number extraction
test_solution = "<SOLUTION>  0.34  </SOLUTION>"
extracted_numbers = match_numbers.findall(test_solution)

print(f"Test text: {test_solution}")
print(f"Extracted numbers: {extracted_numbers}")
print("Number extraction regular expression works fine" if extracted_numbers else "Number extraction failed")

extracted_numbers
```

```Python
def check_numbers(prompts, completions, answer, **kwargs):
    """
    Reward function 4: check the number extraction ability
    
    This function checks specifically whether the model can output a valid number inside the SOLUTION markers,
    and compares it with the reference answer by exact numeric value.
    
    Args:
        prompts: the list of input prompts
        completions: the list of completed texts generated by the model
        answer: the list of reference answers
        **kwargs: other parameters
    
    Returns:
        list: the list of reward scores for each completed text
    """
    question = prompts[0][-1]["content"]
    responses = [completion[0]["content"] for completion in completions]

    # Use the number extraction regular expression to extract numbers from the responses
    extracted_responses = [
        guess.group(1)
        if (guess := match_numbers.search(r)) is not None else None \
        for r in responses
    ]

    scores = []
    
    # Print debug information (shown during training)
    print('*'*20, f"Question:\n{question}", 
          f"\nAnswer:\n{answer[0]}", 
          f"\nResponse:\n{responses[0]}", 
          f"\nExtracted:\n{extracted_responses[0]}")
    
    for guess, true_answer in zip(extracted_responses, answer):
        # If the number cannot be extracted, the score is 0
        if guess is None:
            scores.append(0)
            continue
            
        # Try to convert the extracted answer and the reference answer to numbers and compare
        try:
            true_answer_num = float(true_answer.strip())
            guess_num = float(guess.strip())
            # Give a reward when the numbers match exactly, otherwise 0
            scores.append(1.5 if guess_num == true_answer_num else 0.0)
        except:
            # The score is 0 when the conversion fails
            scores.append(0)
            continue
            
    return scores

print("Reward function 4 explanation:")
print("- Checks specifically the number extraction inside the SOLUTION markers")
print("- Numbers match exactly: +1.5 points")
print("- Number cannot be extracted or does not match: 0 points")
print("- Used to make sure that the model output contains a valid number")
```

## Step 8: Configure the GRPO training parameters

**GRPO part**

```Python
# Set the maximum length of the prompt
max_prompt_length = 256

# Import the GRPO related configuration and trainer
from trl import GRPOConfig, GRPOTrainer

# Create the GRPO training configuration
training_args = GRPOConfig(
    # Optimizer parameters
    learning_rate = 5e-6,           # Learning rate: GRPO usually uses a smaller learning rate
    adam_beta1 = 0.9,               # The beta1 parameter of the Adam optimizer
    adam_beta2 = 0.99,              # The beta2 parameter of the Adam optimizer
    weight_decay = 0.1,             # Weight decay, prevents overfitting
    optim = "adamw_torch_fused",    # Use the fused AdamW optimizer, more efficient
    
    # Learning rate schedule
    warmup_ratio = 0.1,             # Learning rate warmup ratio
    lr_scheduler_type = "cosine",   # Cosine learning rate schedule
    
    # Training batch settings
    per_device_train_batch_size = 1,        # Batch size per device
    gradient_accumulation_steps = 1,        # Gradient accumulation steps (you can increase to 4 for smoother training)
    num_generations = 4,                    # Number of candidates generated for each prompt (reduce when VRAM is low)
    
    # Sequence length control
    max_prompt_length = max_prompt_length,                      # Maximum length of the prompt
    max_completion_length = max_seq_length - max_prompt_length, # Maximum length of the completion
    
    # Training control
    max_steps = 50,                 # Maximum training steps (for the demo. Use more for real training)
    save_steps = 50,                # Step interval for saving the model
    max_grad_norm = 0.1,            # Gradient clipping threshold
    
    # Logging and monitoring
    logging_steps = 1,              # Logging interval
    report_to = "swanlab",          # Change this to swanlab
    output_dir = "outputs",         # Output directory
)

print("GRPO training configuration is ready!")
print(f"- Maximum training steps: {training_args.max_steps}")
print(f"- Candidates per step: {training_args.num_generations}")
print(f"- Learning rate: {training_args.learning_rate}")
print(f"- Uses SwanLab for visualization monitoring")
```

## Step 9: Run the GRPO training

```Python
# Create the GRPO trainer
# The trainer combines the model, the reward functions, the training parameters, and the dataset
trainer = GRPOTrainer(
    model = model,                  # The model to train
    processing_class = tokenizer,   # The tokenizer (used for text processing)
    
    # Reward function list: these functions evaluate the model output quality
    reward_funcs = [
        match_format_exactly,           # Reward function 1: strict format match
        match_format_approximately,     # Reward function 2: approximate format match
        check_answer,                   # Reward function 3: answer correctness
        check_numbers,                  # Reward function 4: number extraction
    ],
    
    args = training_args,           # Training configuration parameters
    train_dataset = dataset,        # Training dataset
)

print("GRPO trainer is ready!")
print("Included reward functions:")
print("1. match_format_exactly - checks the full format")
print("2. match_format_approximately - checks marker usage")
print("3. check_answer - checks answer correctness")
print("4. check_numbers - checks number extraction")
print("\nStart training...")

# Start the GRPO training
# Note: a lot of debug information is shown during training, including the question, the answer, and the model output
trainer.train()
```

## Step 10: Test the trained model

**Call the model after training**

```Python
# Build the test messages
# Use the same system prompt as in training, but ask a new question
messages = [
    {"role": "system", "content": system_prompt},  # Use the same format guidance
    {"role": "user",   "content": "What is the sqrt of 101?"},  # A new math question
]

# Convert the messages into the model input format
text = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True,  # Add the generation prompt, tells the model to start answering
    tokenize = False,              # Do not tokenize yet, keep the text format
)

print("Test question: What is the sqrt of 101?")
print("Expected output format:")
print("- Contains the reasoning process <start_working_out> ... <end_working_out>")
print("- Contains the final answer <SOLUTION> ... </SOLUTION>")
print("\nModel output:")

# Import the text streamer, used to show the generation process in real time
from transformers import TextStreamer

# Generate the answer
_ = model.generate(
    **tokenizer(text, return_tensors = "pt").to("cuda"),  # Convert the input to tensors and move it to the GPU
    max_new_tokens = 64,       # Limit the output length (you can increase it as needed)
    
    # Generation parameters recommended for Gemma-3
    temperature = 1.0,         # Controls the randomness of the output
    top_p = 0.95,             # Nucleus sampling parameter
    top_k = 64,               # top-k sampling parameter
    
    # Real time output stream
    streamer = TextStreamer(tokenizer, skip_prompt = True),  # Skip the input prompt, show only the generated content
)
```

## Step 11: Save the trained model

**Save the model**

```Python
# Save the LoRA adapter (recommended way)
# This way saves only the LoRA weights added during training. The files are small.
print("Saving the LoRA adapter...")

model.save_pretrained("gemma-3")      # Save the model (contains the LoRA weights)
tokenizer.save_pretrained("gemma-3")  # Save the tokenizer

print("LoRA adapter and tokenizer saved to the 'gemma-3' directory")
print("Saved content:")
print("- adapter_config.json: the LoRA configuration file")
print("- adapter_model.safetensors: the LoRA weight file")
print("- tokenizer related files")
print("\nHow to use:")
print("1. First load the original Gemma3-4B model")
print("2. Then load this LoRA adapter")
print("3. Now you have the fine-tuned model")
```

```Python
# Optional: save the full fine-tuned model
# Merge the LoRA weights into the original model to make one full model file
if False:  # Set to True to run the save
    print("Saving the full fine-tuned model...")
    model.save_pretrained_merged("gemma-3-finetune", tokenizer)
    print("Full model saved to the 'gemma-3-finetune' directory")
    print("Note: the full model file is large (several GB), but it does not need the original model at use time")
```

```Python
# Optional: save in GGUF format
# The GGUF format supports quantization. The file is smaller and inference is faster.
if False:  # Set to True to run the save
    print("Saving the GGUF format model...")
    model.save_pretrained_gguf(
        "gemma-3-finetune",
        quantization_type = "Q8_0",  # Quantization type: currently supports Q8_0, BF16, F16
    )
    print("GGUF format model saved")
    print("Features:")
    print("- Smaller file (compressed by quantization)")
    print("- Faster inference")
    print("- Suits deployment to edge devices")
    print("- Can be loaded with tools such as llama.cpp")
```

## Swanlab

![SwanLab training dashboard](/images/gemma3/06-02.webp)

> ++[SwanLab](https://github.com/swanhubx/swanlab)++ is an open source model training record tool for AI researchers. It provides training visualization, automatic logging, hyperparameter recording, experiment comparison, and multi-person collaboration. On `SwanLab`, researchers can find training problems from intuitive visual charts, compare several experiments to find research ideas, and break down team communication barriers through online link sharing and organization based multi-person collaborative training.

### Why record training?

Compared with software development, model training is more like an experimental science. Behind a high quality model there are often thousands of experiments. Researchers must keep trying, recording, and comparing, and build experience, to find the best model structure, hyperparameters, and data mixture. In this work, how to record and compare efficiently is critical to improving research efficiency.

### Where to use it?

We suggest that you first register an account at the ++[SwanLab official site](https://swanlab.cn/)++, then select it in the GRPO training initialization stage.

```Python
from trl import GRPOConfig, GRPOTrainer
training_args = GRPOConfig(
    # Optimizer parameters
    learning_rate = 5e-6,           # Learning rate: GRPO usually uses a smaller learning rate
    adam_beta1 = 0.9,               # The beta1 parameter of the Adam optimizer
    adam_beta2 = 0.99,              # The beta2 parameter of the Adam optimizer
    weight_decay = 0.1,             # Weight decay, prevents overfitting
    optim = "adamw_torch_fused",    # Use the fused AdamW optimizer, more efficient
    
    # Learning rate schedule
    warmup_ratio = 0.1,             # Learning rate warmup ratio
    lr_scheduler_type = "cosine",   # Cosine learning rate schedule
    
    # Training batch settings
    per_device_train_batch_size = 1,        # Batch size per device
    gradient_accumulation_steps = 1,        # Gradient accumulation steps (you can increase to 4 for smoother training)
    num_generations = 4,                    # Number of candidates generated for each prompt (reduce when VRAM is low)
    
    # Sequence length control
    max_prompt_length = max_prompt_length,                      # Maximum length of the prompt
    max_completion_length = max_seq_length - max_prompt_length, # Maximum length of the completion
    
    # Training control
    max_steps = 50,                 # Maximum training steps (for the demo. Use more for real training)
    save_steps = 50,                # Step interval for saving the model
    max_grad_norm = 0.1,            # Gradient clipping threshold
    
    # Logging and monitoring
    logging_steps = 1,              # Logging interval
    report_to = "swanlab",          # Change this to swanlab
    output_dir = "outputs",         # Output directory
)
```

### The experiment records for this test

#### GRPO stage

![SwanLab GRPO stage charts](/images/gemma3/06-03.webp)
After 400 steps the loss changes clearly.

## Tutorial summary

Congratulations! You have finished the Gemma3-4B GRPO fine-tuning tutorial.

### Core concepts covered in this tutorial:

1. **GRPO fine-tuning**: use reward functions to guide the model to learn a specific output format
2. **LoRA technique**: an efficient parameter fine-tuning method that saves VRAM and time
3. **Reward function design**: a multi-level evaluation system, from format to content
4. **Structured output**: train the model to output the reasoning process and the answer in a specific format
5. **SwanLab monitoring**: track the training progress and metric changes in real time

### Skills learned:

- Set up a GRPO training environment
- Design multi-dimensional reward functions
- Configure LoRA parameters for efficient fine-tuning
- Process a math reasoning dataset
- Monitor and analyze the training process
- Save and deploy the fine-tuned model

### Further exploration:

1. **Adjust the reward functions**: design more complex evaluation mechanisms
2. **Extend the dataset**: use a larger or a different type of dataset
3. **Optimize the parameters**: try different LoRA configurations and training parameters
4. **Model evaluation**: evaluate the model performance on a test set in a systematic way
5. **Application deployment**: integrate the model into a real application

### Notes:

- This tutorial uses fewer training steps as a demo. In real use, use more steps.
- You can adjust the batch size and the generation count based on your VRAM.
- SwanLab provides rich visualization features. We suggest that you explore them in depth.

Thanks for learning! If you have any questions, check the SwanLab experiment records or run the code again.

## Summary

Congratulations! At this point you have built a simple RL practice. You have the specific steps to fine-tune a large model such as Gemma3 with Unsloth using GRPO. You can also feel the strong advantages of Unsloth in raising the training speed sharply and reducing VRAM usage clearly, which makes complex reinforcement learning experiments possible with limited resources. If you support our work, please give us a star. This is our biggest motivation to keep updating.

## Related links

- Full runnable code: [Github](https://github.com/datawhalechina/self-llm/blob/master/models/Gemma3/6-gemma3-4B%20-it%20GRPO微调及通过swanlab可视化.ipynb)
- Survey: https://arxiv.org/abs/2001.06921
- deepseek-r1: https://arxiv.org/abs/2501.12948
- Math principle: https://blog.csdn.net/weixin\_38991876/article/details/146474767
- Unsloth: https://docs.unsloth.ai/
