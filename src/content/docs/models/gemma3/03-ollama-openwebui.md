---
title: "Gemma 3 4b-it with Ollama and Open WebUI"
description: "Install Ollama and Open WebUI, run the Gemma 3 4b model locally, and test it in a browser."
---

Ollama is an open source large language model service tool. It helps users run large models **locally** and quickly.

Open WebUI is an **extensible, feature rich, and user friendly self-hosted WebUI**. It is designed to operate fully offline. It supports many LLM runners, including Ollama and OpenAI compatible APIs.

This tutorial uses Ollama to **deploy locally** the gemma 3-4b model. It uses Open WebUI to deploy the web interface.

## Environment setup

The base environment for this page is:

```
ubuntu 22.04
python  3.12
pytorch 2.5.1
cuda 12.4
```

> This page assumes that the learner has installed the environment above. Install it first if it is missing.

## Install Ollama

### 1. Install on macOS and Windows

macOS users download and install Ollama from [this installer link](https://ollama.com/download/Ollama-darwin.zip).

Windows users download and install Ollama from [this installer link](https://ollama.com/download/OllamaSetup.exe).

### 2. Install on Linux

Option one: enter the command below in the terminal to **install Ollama automatically**.

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Option two: enter the commands below in the terminal to **install Ollama manually**.

```bash
curl -L https://ollama.com/download/ollama-linux-amd64.tgz -o ollama-linux-amd64.tgz
sudo tar -C /usr -xzf ollama-linux-amd64.tgz
```
If the installer cannot download, change the GitHub mirror and try again.

```bash
curl -L https://git.886.be/https://github.com/ollama/ollama/releases/download/v0.6.0/ollama-linux-amd64.tgz -o ollama-linux-amd64.tgz
sudo tar -C /usr -xzf ollama-linux-amd64.tgz
```

> Some students run into problems when they set up the environment. For them we prepared a gemma-3-4b-it image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-gemma3***


## Run Ollama

```bash
ollama serve
```

## Download and run the Gemma 3 4b model

```bash
ollama run gemma3:4b
```

## Check the model status

```bash
ollama ps
```

## Download Open WebUI

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Switch the pypi mirror to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install open-webui==0.5.20
```

## Run Open WebUI

```bash
open-webui serve
```

Open WebUI runs on port 8080 by default. To change the service port, enter the command below:

```bash
open-webui serve --port 6006
```

If an error such as `Connection to huggingface.co timed out` appears, add an environment variable to change the mirror. Then run the service again:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## Open Open WebUI

Open a browser and visit http://localhost:6006 to open Open WebUI.

After you start the Ollama service and run the gemma 3-4b model, Open WebUI detects the Ollama service automatically and calls the gemma 3-4b model automatically.

![Open WebUI detecting the Ollama service](/images/gemma3/03-1.webp)

## Test the gemma 3-4b model

![Testing the gemma 3-4b model in Open WebUI](/images/gemma3/03-2.webp)
