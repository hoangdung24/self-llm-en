---
title: "InternLM2-7B-chat WebDemo Deployment"
description: "Deploy the InternLM2-7B-chat WebDemo with Streamlit on AutoDL, including model download and SSH port forwarding."
---

InternLM2 is the second generation of the Shusheng Puyu large model. It releases open source 7 billion parameter base and chat models for practical use, called InternLM2-Chat-7B. The model has these features:

- It effectively supports an extra long context of 200 thousand words. The model nearly perfectly performs long text "needle in a haystack" on a 200 thousand word input. Its performance on long text tasks such as LongBench and L-Eval also reaches the leading level among open source models. You can try the 200 thousand word extra long context inference with LMDeploy.
- Overall performance improves in all areas. Each capability dimension improves fully compared to the previous generation. Gains in reasoning, math, code, chat experience, instruction following, and creative writing are especially notable. Overall performance reaches the leading level of open source models of the same size. On key capability tests, InternLM2-Chat-20B can match or even exceed ChatGPT (GPT-3.5).
- Code interpreter and data analysis. With a code interpreter, InternLM2-Chat-20B can reach a level similar to GPT-4 on GSM8K and MATH. Based on strong abilities in math and tools, InternLM2-Chat provides practical data analysis.
- Upgraded tool calling. Based on stronger and more general instruction understanding, tool selection, and result reflection, the new model supports building complex agents more reliably. It supports effective multi turn calls to tools and completes complex tasks.

## Environment preparation

Rent a machine with a 3090 or similar GPU with 24G of memory on the Autodl platform. In the image selection, choose PyTorch-->2.0.0-->3.8(ubuntu20.04)-->11.8, as shown below.

![Screenshot of the machine configuration options](/images/internlm2/3-1.webp)

Next, open the JupyterLab of the server you just rented, and create a new `Internlm2-7b-chat-web.ipynb` file.

![Screenshot of creating the notebook file](/images/internlm2/3-2.webp)

Change the pip source and install the dependency packages. Write the code below in the ipynb file and click run.

```
# Upgrade pip
!python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
!pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Install python dependencies
!pip install modelscope==1.9.5
!pip install transformers==4.36.2
!pip install streamlit==1.24.0
!pip install sentencepiece==0.1.99
!pip install accelerate==0.24.1
!pip install transformers_stream_generator==0.0.4
pip install protobuf
```

If you run it in a terminal, use the commands below directly.

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Install python dependencies
pip install modelscope==1.9.5
pip install transformers==4.36.2
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
pip install transformers_stream_generator==0.0.4
```

## Model download

InternLM2-chat-7b model:

* [huggingface](https://huggingface.co/internlm/internlm2-chat-7b)
* [modelscope](https://modelscope.cn/models/Shanghai_AI_Laboratory/internlm2-chat-7b/summary)

### Download with modelscope

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path of the model.

In the `Internlm2-7b-chat-web.ipynb` file, create a new code block and run it to download the `internlm2-chat-7b` model. The model download takes time, so we go straight ahead to [Code preparation](#code-preparation).

```
from modelscope import snapshot_download

model_dir = snapshot_download('Shanghai_AI_Laboratory/internlm2-chat-7b', cache_dir='/root/autodl-tmp', revision='master')
```

![Screenshot of the model download code block](/images/internlm2/3-3.webp)

## Code preparation

### Pull the source code

For the operations below, you can open a new command line terminal while jupyter downloads the model.

```
# Start the image accelerator
source /etc/network_turbo

cd /root/autodl-tmp
# Download the Internlm code
git clone https://github.com/InternLM/InternLM.git
# Remove the proxy
unset http_proxy && unset https_proxy
```

![Screenshot of cloning the InternLM source code](/images/internlm2/3-4.webp)

### Install dependencies

```
# Enter the source directory
cd /root/autodl-tmp/InternLM/
# Install internlm dependencies
pip install -r requirements.txt
```

### Run with the **InternLM** web_demo

In `/root/autodl-tmp/InternLM/chat/web_demo.py`, replace the model on line 183 and line 186 with the local path `/root/autodl-tmp/Shanghai_AI_Laboratory/internlm2-chat-7b`.

![Screenshot of editing the model path in web_demo.py](/images/internlm2/3-5.webp)

After you finish the edit, start the `web_demo.py` file.

```
# Enter the source directory
cd /root/autodl-tmp/InternLM/
streamlit run ./chat/web_demo.py
```

![Screenshot of starting the web_demo.py file](/images/internlm2/3-6.webp)

Now we use ssh port forwarding to map the service started on `autodl` to a local port. Use the commands below. Open `powershell` on your local machine.

```
ssh -CNg -L 8501:127.0.0.1:8501 -p 【你的autodl机器的ssh端口】 root@[你的autodl机器地址]
ssh -CNg -L 8501:127.0.0.1:8501 -p 36494 root@region-45.autodl.pro
```

![Screenshot of the ssh port forwarding command](/images/internlm2/3-7.webp)

After the model loads, you can chat with InternLM2-Chat-7B, as shown below:

![Screenshot of the chat with InternLM2-Chat-7B](/images/internlm2/3-8.webp)
