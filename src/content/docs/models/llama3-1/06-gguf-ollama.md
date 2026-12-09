---
title: "Convert a GGUF Model and Run It Locally with Ollama"
description: "Convert a base model and a LoRA adapter to GGUF and import them into Ollama for local deployment."
---

## Introduction

In the previous lesson, [LoRA Fine-Tuning](/models/llama3-1/04-lora), we covered the dataset format for building a large language model fine-tune, dataset preprocessing, and Q-LoRA fine-tuning of a large model. In this chapter we come to the **deployment of the large model**.
In the model deployment scenario, we want the deployed model service to provide a standard API. The framework that deploys the model must also stay compatible with Cuda. **Ollama** becomes a good choice here.
This article uses **model import into Ollama** to finish the local deployment of the large model plus LoRA.

## Introduction to Ollama

Ollama is a tool that simplifies local deployment and running of large language models. It provides a lightweight and easy-to-extend framework. Developers can deploy and manage large models locally with it. With Ollama, developers can access and manage original pre-trained large models. They can also import their own large models without worrying about the low-level details.

Ollama mainly supports model files in the **GGUF** format. GGUF (GPT-Generated Unified Format) is a binary format designed for efficient running of LLMs. It was introduced by the `llama.cpp` project and replaces the older GGML format. You can download a pre-converted original GGUF model from Hugging face, or convert one yourself with `llama.cpp`.
## What Is GGUF

The full name of the GGUF format is (GPT-Generated Unified Format). When we talk about GGUF, we must also mention its predecessor GGML (GPT-Generated Model Language). GGML is a tensor library designed specifically for machine learning. It dates back to 2022/10. Its purpose was to have a single-file shared format that is easy to run for inference on GPUs and CPUs of different architectures. But in later development, it ran into problems with a lack of flexibility, compatibility, and maintenance difficulty.

From the introduction to the Ollama part above, we can see that a model file trained with pytorch cannot be imported into ollama directly. It must first be converted to a `.gguf` file. This section explains how to export a trained model to a gguf file.

## Convert the Base Model and the LoRA File to GGUF by Hand

### Download the Base Model from Hugging Face
The most intuitive way is to download the model with git clone. But because each part of an LLM is measured in GB, and to avoid an OOM Error, it is simpler to write a small download.py in Python.

```shell
# Install huggingface_hub
pip install huggingface_hub
```

Run the code below.

```python
from huggingface_hub import snapshot_download
model_id="unsloth/Llama-3.1-8B-Instruct"
snapshot_download(repo_id=model_id, local_dir="yout_path",
                          local_dir_use_symlinks=False, revision="main")
```

### Convert the Model to GGUF
#### Clone llama.cpp
In the console, run the code below to clone the project to your local machine.

```shell
git clone https://github.com/ggerganov/llama.cpp.git

cd llama.cpp
```

Download the latest precompiled files directly from [release](https://github.com/ggerganov/llama.cpp/releases/tag/b3878) to your local machine. Unzip them into the llama.cpp directory. ==**Note: please download the version compiled with CUDA. Please choose according to your own Cuda version**==

![Download page for the precompiled llama.cpp files](/images/llama3-1/06-1.webp)
#### Create a Virtual Environment
##### Use conda

```shell
conda create -n llamacpp
conda activate llamacpp
```

##### Use venv

```shell
python -m venv llamacpp
.\venv\Scripts\activate
```

#### Install the Environment Dependencies

```shell
pip install -r .\requirements.txt
```

#### Convert the Base Model

Run `convert_hf_to_gguf.py`. This script converts a model in Hugging Face format to GGUF format. Follow these steps:

1. Make sure that you are in the `llama.cpp` directory and that the Python virtual environment is active.

2. Run the script with the command below:
```shell
python convert_hf_to_gguf.py --outfile <gguf_path> <base_model_path>
```
- The `--outfile` argument sets the output path of the converted GGUF file.
- The last argument is the path of the Hugging Face model you want to convert.

Make sure that all paths and file names are correct before you run these scripts, and that all required dependencies are installed.

The log shows that the export succeeded.
![Terminal output showing the GGUF export succeeded](/images/llama3-1/06-2.webp)
#### Convert the LoRA Adapter

Continue with the command below to run the script.
```shell
python .\convert_lora_to_gguf.py --outfile <lora_gguf_path> --base <base_model_path>   <lora_model_path>
```

- The `--outfile` argument sets the output path of the converted GGUF file
- The `--base` argument sets the address of the base model before the gguf conversion
- The last argument is the path of the LoRA model you want to convert

### Create a Model Based on the GGUF File

If you have a GGUF-based model or adapter, you can import it into Ollama with an Ollama modelfile.

A `Modelfile` is a configuration file for a model. It must contain this information:

*  `FROM` (required): the GGUF file address of the model
*  `ADAPTER`: the LORA adapter address of the model. It must also be converted to a GGUF file
*  `TEMPLATE`: the prompt template of the model. **It is recommended to reuse the TEMPLATE of the base model**

```Modelfile
FROM /path/to/model.gguf
ADAPTER /path/to/adapter.gguf
TEMPLATE 基础模型的template
```

Create a `my_lora_adapter.Modelfile` file and fill in the information following the template above. After creation, create the model with the command below.

```shell
ollama create <modelname> -f my_lora_adapter.Modelfile
```
Run `ollama list` again and you can see your own model.

![Ollama list showing the new model](/images/llama3-1/06-3.webp)

# Summary

Converting a model and a LoRA adapter to GGUF format needs these steps: download the LLM to your local machine, prepare the environment and install dependencies, use the script to convert the Hugging Face model to GGUF format, then convert the LoRA adapter to GGUF. Later we introduced ollama and the Modelfile file. With these commands you can quickly use ollama to deploy a fine-tuned Lora adapter.
