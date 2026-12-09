---
title: "ChatGLM3-6B-chat"
description: "Run the ChatGLM3-6B web demo with Streamlit on AutoDL and map port 6006 to the local machine."
---

## Environment Setup

On the [autodl](https://www.autodl.com/) platform, rent a GPU machine such as a 3090 with 24G of VRAM. Select the image `PyTorch` --> `2.0.0` --> `3.8(ubuntu20.04)` --> `11.8` as shown below.

![Screenshot of the image selection on AutoDL](/images/chatglm/image-1.webp)

Next, open the `JupyterLab` of the server you just rented. Open its terminal to start environment setup, model download, and demo execution.

Change the pip source and install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope
pip install transformers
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

Change the code path. In `/root/autodl-tmp/ChatGLM3/basic_demo/web_demo2.py`, replace the model on line 13 with the local `/root/autodl-tmp/ZhipuAI/chatglm3-6b`.

![Screenshot of the model path to change in web_demo2.py](/images/chatglm/image-2.webp)


## Demo Run

Edit the `requirements.txt` file and delete `torch` from it. The environment already has `torch`, so there is no need to install it again. Then run the commands below:
    
```shell
cd /root/autodl-tmp/ChatGLM3
pip install -r requirements.txt
```

Run the commands below to start the inference service.

```shell
cd /root/autodl-tmp/ChatGLM3
streamlit run ./basic_demo/web_demo2.py --server.address 127.0.0.1 --server.port 6006
```

Map the `autodl` port to the local [http://localhost:6006](http://localhost:6006/) to see the demo interface.

Note: the model loads only after you open the `http://localhost:6006` page in the browser, as shown below:

![Screenshot of the running ChatGLM3-6B web demo](/images/chatglm/image-3.webp)
