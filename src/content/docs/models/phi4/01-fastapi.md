---
title: "Phi-4 FastAPI Deployment and Serving"
description: "Install the Phi-4 environment, download the model, serve it with FastAPI, and call the API with curl, Python requests, or ApiPost."
---

## Environment Setup

The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This page assumes that you have already installed the PyTorch (cuda) environment above. Install it yourself if you have not.

Change the pip source to speed up the download, then install the dependency packages.

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install transformers==4.44.2
pip install huggingface-hub==0.25.0
pip install accelerate==0.34.2
pip install modelscope==1.18.0
pip install fastapi==0.115.1
pip install uvicorn==0.30.6
```

> Some learners may have trouble with the environment setup. We prepared a Phi-4 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly. ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-phi4***

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name (how do you find this name? Search the model in the ModelScope community, as shown in the boxed area in the figure), the `cache_dir` argument is the model download path, and the `revision` argument defaults to `master`.

Create a file named `model_download.py` in `/root/autodl-tmp` and enter the content below. Save the file after you paste the code. Run `python model_download.py` to start the download. The model size is about 28 GB, and the download takes about 10 to 20 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('LLM-Research/phi-4', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your own model download path.

## Code Preparation

Create a file named `api.py` under the `/root/autodl-tmp` path and enter the content below. Save the file right after you paste the code.
The code below has detailed comments. If anything is unclear, feel free to open an issue.

```python
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn
import json
import datetime
import torch

# Create the FastAPI application
app = FastAPI()

# Endpoint that handles POST requests
@app.post("/")
async def create_item(request: Request):
    global model, tokenizer  # Declare global variables so the model and tokenizer are usable inside the function
    json_post_raw = await request.json()  # Get the JSON data of the POST request
    print("json_post_raw", json_post_raw)
    
    prompt = json_post_raw.get('prompt')  # Get the prompt from the request
    history = json_post_raw.get('history', [])  # Get the history messages from the request, default is an empty list

    # Build the message list, including history messages and the current prompt
    messages = history + [{"role": "user", "content": prompt}]

    # Call the model to generate the reply
    input_ids = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to(model.device)
    generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # Update the history messages and add the current conversation to the history
    updated_history = messages + [{"role": "assistant", "content": response}]

    now = datetime.datetime.now()  # Get the current time
    time = now.strftime("%Y-%m-%d %H:%M:%S")  # Format the time as a string

    # Build the response JSON
    answer = {
        "response": response,
        "history": updated_history,  # Return the updated history messages
        "status": 200,
        "time": time
    }

    # Build the log message
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(response) + '"'
    print(log)  # Print the log
    return answer  # Return the response

# Main function entry point
if __name__ == '__main__':
    # Load the pre-trained tokenizer and model
    model_name_or_path = '/root/autodl-tmp/LLM-Research/phi-4'
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
    tokenizer.pad_token_id = tokenizer.eos_token_id = 100265
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map="auto", torch_dtype=torch.bfloat16)

    # Start the FastAPI application
    # Port 6006 lets you map the AutoDL port to your local machine, so you can use the api locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the application on the given port and host
```

## API Deployment

#### Start the api service

Enter the following command in the terminal.

```shell  
cd /root/autodl-tmp
python api.py
```  

```shell
python /root/api.py
```  

By default the service deploys on port 6006. When loading finishes, the following message means success.
![Model loaded successfully](/images/phi4/image01-1.webp)

#### (Optional) AutoDL platform - SSH port mapping

```bash
ssh -CNg -L 6006:127.0.0.1:6006 -p 【your autodl machine ssh port】 root@[your autodl machine address]
ssh -CNg -L 6006:127.0.0.1:6006 -p 36494 root@region-45.autodl.pro
```

## Call the API

### Method 1: Curl call

Call the service through the POST method. You can use curl as shown below.

```shell
curl -X POST "http://127.0.0.1:6006" -H "Content-Type: application/json" -d "{\"prompt\": \"你好\", \"history\": []}"
```  

![Calling the model](/images/phi4/image01-2.webp)

### Method 2: Python requests library call

#### Code preparation

Create a file named `py_api.py` under the `/root/autodl-tmp` path and enter the content below. Save the file after you paste the code.

```python
import requests

url = "http://127.0.0.1:6006/"
# The history argument can be an empty list, that is [], which means there is no history conversation
payload = {
    "prompt": "刚才我们再聊什么？",
    "history": [
        {
            "role": "user",
            "content": "今天星期几"
        },
        {
            "role": "assistant",
            "content": "今天星期三"
        },
        {
            "role": "user",
            "content": "明天星期几？"
        },
        {
            "role": "assistant",
            "content": "明天是星期四。"
        }
    ]
}
headers = {
    "Content-Type": "application/json",
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.6261.94 Safari/537.37",
    "Connection": "keep-alive"
}

response = requests.request("POST", url, json=payload, headers=headers)

print(response.text)
```

#### Run the code

Enter the following command in the terminal to run the code:

```shell
python /root/autodl-tmp/py_api.py
```

#### Call result:
![Python requests call result](/images/phi4/image01-3.webp)


### Method 3: ApiPost call

Use the ApiPost software to test the usage of history:

#### Header parameters:
```
Content-Type: application/json
```

#### Json parameters:

```json
{
    "prompt": "刚才我们再聊什么？",
    "history": [
		{
			"role": "user",
			"content": "今天星期几"
		},
		{
			"role": "assistant",
			"content": "今天星期三"
		},
		{
			"role": "user",
			"content": "明天星期几？"
		},
		{
			"role": "assistant",
			"content": "明天是星期四。"
		}
	]
}
```

Illustrated result:
![ApiPost call example 1](/images/phi4/image01-4.webp)
![ApiPost call example 2](/images/phi4/image01-5.webp)
