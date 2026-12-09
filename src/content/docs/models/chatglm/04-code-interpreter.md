---
title: "ChatGLM3-6B Code Interpreter"
description: "Run the ChatGLM3-6B Code Interpreter demo with the composite_demo on AutoDL."
---

> Note that this project requires Python 3.10 or higher.

## Environment Setup

Because the project requires `python 3.10` or higher, we rent a GPU machine such as a 3090 with 24G of VRAM on the [autodl](https://www.autodl.com/) platform. Select the image `Miniconda` --> `conda3` --> `3.10(ubuntu20.04)` --> `11.8` as shown below.

![Screenshot of the Miniconda image selection on AutoDL](/images/chatglm/image-4.webp)

Next, open the `JupyterLab` of the server you just rented. Open its terminal to start environment setup, model download, and demo execution.

Change the pip source and install the dependencies.

```bash
# Change the pypi source to speed up library installation
# Upgrade pip
python -m pip install --upgrade pip

pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.9.5
pip install transformers==4.35.2

pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu117
```

## Model Download

Use the `snapshot_download` function in `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the download path of the model.

Create a `download.py` file under `/root/autodl-tmp` and put the content below in it. Save the file after you paste the code, as shown below. Then run `python /root/autodl-tmp/download.py` to start the download. The model size is 14 GB. The download takes about 10 to 20 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('ZhipuAI/chatglm3-6b', cache_dir='/root/autodl-tmp', revision='master')
```

## Code Preparation

First `clone` the code. Turn on the academic mirror acceleration that comes with the autodl platform. For details on academic mirror acceleration, see: https://www.autodl.com/docs/network_turbo/

```shell
source /etc/network_turbo
```

Then change the path and clone the code.

```shell
cd /root/autodl-tmp
git clone https://github.com/THUDM/ChatGLM3.git
```

Switch to the commit version that matches the tutorial commit version, so everyone can reproduce it better.

```shell
cd ChatGLM3
git checkout f823b4a3be9666b9b2a9daa43b29659e876a040d
```

Finally, turn off the mirror acceleration, because the acceleration may affect the normal network and cause trouble for later downloads of other models.

```shell
unset http_proxy && unset https_proxy
```

Then change the path to the `composite_demo` directory and install the related dependencies.
```bash
cd /root/autodl-tmp/ChatGLM3/composite_demo
pip install -r requirements.txt
```

## Demo Run

Run the code below in the terminal to import the model path and the Jupyter kernel:

```shell
export MODEL_PATH=/root/autodl-tmp/ZhipuAI/chatglm3-6b
export IPYKERNEL=python3
```

Then run the code below to start the demo:

```shell
streamlit run /root/autodl-tmp/ChatGLM3/composite_demo/main.py --server.address 127.0.0.1 --server.port 6006
```

As shown below, you can now enjoy the Code Interpreter.

![Screenshot of the running Code Interpreter demo](/images/chatglm/image-5.webp)
