---
title: "Llama 3.1 8B Instruct FastAPI Deployment and Serving"
description: "Deploy Llama 3.1 8B Instruct with FastAPI and call the service with curl or Python requests."
---

## Environment Preparation

This article uses the following base environment:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```
> This article assumes that the learner has installed the Pytorch (cuda) environment above. If not, install it first.

First change the `pip` source to speed up downloads, then install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install fastapi==0.111.1
pip install uvicorn==0.30.3
pip install modelscope==1.16.1
pip install transformers==4.43.2
pip install accelerate==0.32.1
```

> Some learners may hit problems when configuring the environment. We prepared a LLaMA3-1 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-llama3.1***


## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the model download path.

Create a file named `model_download.py` and put the content below in it. Save the file after pasting, as shown in the image. Run `python model_download.py` to start the download. The model size is 15GB. The download takes about 5 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('LLM-Research/Meta-Llama-3.1-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your own model download path.

## Code Preparation

Create a file named `api.py` and put the content below in it. Save the file after pasting. The code has detailed comments. If you do not understand something, open an issue.

```python
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn
import json
import datetime
import torch

# Set the device parameters
DEVICE = "cuda"  # Use CUDA
DEVICE_ID = "0"  # CUDA device ID. Leave empty if not set
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE  # Combine the CUDA device information

# Function to clear GPU memory
def torch_gc():
    if torch.cuda.is_available():  # Check if CUDA is available
        with torch.cuda.device(CUDA_DEVICE):  # Specify the CUDA device
            torch.cuda.empty_cache()  # Clear the CUDA cache
            torch.cuda.ipc_collect()  # Collect CUDA memory fragments

# Create the FastAPI application
app = FastAPI()

# Endpoint to handle POST requests
@app.post("/")
async def create_item(request: Request):
    global model, tokenizer  # Declare global variables to use the model and tokenizer inside the function
    json_post_raw = await request.json()  # Get the JSON data of the POST request
    json_post = json.dumps(json_post_raw)  # Convert the JSON data to a string
    json_post_list = json.loads(json_post)  # Convert the string to a Python object
    prompt = json_post_list.get('prompt')  # Get the prompt from the request

    messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
    ]

    # Call the model to generate a reply
    input_ids = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
    generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=512)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    now = datetime.datetime.now()  # Get the current time
    time = now.strftime("%Y-%m-%d %H:%M:%S")  # Format the time as a string
    # Build the response JSON
    answer = {
        "response": response,
        "status": 200,
        "time": time
    }
    # Build the log message
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(response) + '"'
    print(log)  # Print the log
    torch_gc()  # Clear GPU memory
    return answer  # Return the response

# Main entry point
if __name__ == '__main__':
    # Load the pretrained tokenizer and model
    model_name_or_path = '/root/autodl-tmp/LLM-Research/Meta-Llama-3___1-8B-Instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map="auto", torch_dtype=torch.bfloat16)

    # Start the FastAPI application
    # Port 6006 lets you map the AutoDL port to your local machine, so you can use the API locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the application on the given port and host
```

> Note: remember to change `model_name_or_path` to your own model download path.

## API Deployment

Run the command below in the terminal to start the API service:

```shell  
python api.py
```

After loading finishes, you see the information below. That means the service started.

![Terminal output showing the API server started successfully](/images/llama3-1/01-1.webp)

The service listens on port 6006 by default and is called with the POST method. You can call it with curl, as shown below:

```shell
curl -X POST "http://127.0.0.1:6006" \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "你好"}'
```
![curl command calling the API and returning a response](/images/llama3-1/01-2.webp)

You can also call it with the `requests` library in Python, as shown below:

```python
import requests
import json

def get_completion(prompt):
    headers = {'Content-Type': 'application/json'}
    data = {"prompt": prompt}
    response = requests.post(url='http://127.0.0.1:6006', headers=headers, data=json.dumps(data))
    return response.json()['response']

if __name__ == '__main__':
    print(get_completion('你好'))
```

The return value looks like this:

```json
{"response":"你好！很高兴能为你提供帮助。有什么问题我可以回答或者协助你完成吗？","status":200,"time":"2024-06-07 12:24:31"}
```

![API response shown in the terminal](/images/llama3-1/01-3.webp)
