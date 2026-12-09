---
title: "Gemma 3 4b-it Model Service Deployment"
description: "Download a Gemma 3 4b-it GGUF model and serve it locally with Lemonade Server on an AMD Ryzen AI machine."
---

## Base environment setup

The base environment for this page is:

```
----------------
Windows11
CPU AI 395
内存 128G
----------------
```

> Make sure of the version of the AMD chip. Currently AI 395 and AI 370 are supported.

Download and install lemonade-server.
![Downloading lemonade-server](/images/gemma3/11-01.webp)
> The NPU needs a Windows 11 computer with an AMD Ryzen AI 300 series and a driver installation. Download and install the NPU driver first, then continue. See 7-gemma3-4b-itAMD环境部署.md.


First, switch `pip` to a mirror for faster downloads. Then install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Switch the pypi mirror to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install -U huggingface_hub
pip install lemonade-sdk[dev]
```


## Model download

In Windows PowerShell, set the mirror site as shown below.
 > $env:HF_ENDPOINT = "https://hf-mirror.com"

Use the `snapshot_download` function in `huggingface_hub` to download the model. The first argument is the model name. The `cache_dir` argument is the model download path.

Create a `model_download.py` file and paste the content below into it. Save the file promptly after you paste the code, as shown in the image. Then run `python download_model.py ggml-org/gemma-3-4b-it-GGUF "C:\Users\aup\.cache\huggingface\hub\gemma-3-4b-it-GGUF"` to start the download.

```python
#!/usr/bin/env python
"""
Download a Hugging Face model with the Python API
"""
import os
from huggingface_hub import snapshot_download

def download_model(repo_id: str, local_dir: str = None, resume_download: bool = True):
    """
    Download a Hugging Face model
    
    Args:
        repo_id: model repository ID, for example "ggml-org/gemma-3-4b-it-GGUF"
        local_dir: local save directory. If it is None, use the default cache directory.
        resume_download: whether to support resumable download
    """
    print(f"Start downloading the model: {repo_id}")
    print(f"Save location: {local_dir if local_dir else 'default cache directory'}")
    
    try:
        # If a local directory is given, use it. Otherwise use the default cache.
        if local_dir:
            cache_dir = os.path.dirname(local_dir) if os.path.dirname(local_dir) else None
            local_dir_use = local_dir
        else:
            cache_dir = None
            local_dir_use = None
        
        # Download the model
        downloaded_path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir_use,
            cache_dir=cache_dir,
            resume_download=resume_download,
            local_files_only=False
        )
        
        print(f"\nModel download complete!")
        print(f"Save path: {downloaded_path}")
        return downloaded_path
        
    except Exception as e:
        print(f"\nDownload failed: {str(e)}")
        raise

if __name__ == "__main__":
    import sys
    
    # The model downloaded by default
    repo_id = "ggml-org/gemma-3-4b-it-GGUF"
    
    # If a command line argument is given, use it as the model ID
    if len(sys.argv) > 1:
        repo_id = sys.argv[1]
    
    # Optional: give a local save directory
    local_dir = None
    if len(sys.argv) > 2:
        local_dir = sys.argv[2]
    
    download_model(repo_id, local_dir)


```
## Supported hardware accelerators
![Lemonade Server supported hardware accelerators](/images/gemma3/11-05.webp)

## Supported inference engines
![Lemonade Server supported inference engines](/images/gemma3/11-06.webp)

## Start the service
> Enter Lemonade Server in the menu bar to start it. Click the matching icon in the menu.

![Starting Lemonade Server from the menu](/images/gemma3/11-02.webp)

Then select the matching model to start it. It can serve an OpenAI compatible service interface.


![Selecting the model in Lemonade Server](/images/gemma3/11-03.webp)

## Service test

Create a `test.py` file and paste the content below into it. Save the file promptly after you paste the code. The code has detailed comments. If you have questions, open an issue.
```python
# Client library provided by OpenAI to automate request
# and response processing with the server
from openai import OpenAI

# The base_url points to an LLM server, which can either be
# local (localhost address) or cloud-based (web address)
base_url = f"http://localhost:8000/api/v1"

# The `client` instance here provides APIs to request
# LLM invocations from the server
client = OpenAI(
    base_url=base_url,
    api_key="lemonade",  # required, but unused in Lemonade
)

# The `messages` list provides the history of messages from
# the system, assistant, and user roles
messages = [
    {"role":"system", "content":"You are a helpful assistant."},
    {"role":"user", "content":"Hi, how are you?"},
]

# This is the API call that sends the `messages` history to
# the server's specific LLM `model`
# It returns a `completion`, which is OpenAI's way of referring
# to the LLM's reponse to the messages
completion = client.chat.completions.create(
    model="Gemma-3-4b-it-GGUF",
    messages=messages,
)

# This code gets the LLM's response from the `completion`
# and prints it to the screen
response = completion.choices[0].message.content
print(response)

```
The returned result is shown below.
![Lemonade Server test response](/images/gemma3/11-04.webp)
