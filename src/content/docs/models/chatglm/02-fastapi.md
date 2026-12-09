---
title: "ChatGLM3-6B FastAPI Deployment and Serving"
description: "Deploy ChatGLM3-6B as a FastAPI service on AutoDL and call it with curl or Python requests."
---

## Environment Setup

On the [autodl](https://www.autodl.com/) platform, rent a GPU machine such as a 3090 with 24G of VRAM. Select the image `PyTorch` --> `1.11.0` --> `3.8(ubuntu20.04)` --> `11.3` as shown below.

![Screenshot of the image selection on AutoDL](/images/chatglm/image-1.webp)

Next, open the `JupyterLab` of the server you just rented. Open its terminal to start environment setup, model download, and demo execution.

Change the pip source and install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install fastapi==0.104.1
pip install uvicorn==0.24.0.post1
pip install requests==2.25.1
pip install modelscope==1.9.5
pip install transformers==4.37.2
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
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

Create an `api.py` file under the path `/root/autodl-tmp` and put the content below in it. Save the file after you paste the code. The code below has detailed comments. If you do not understand a part, feel free to open an issue.

```python
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn
import json
import datetime
import torch

# Set the device parameters
DEVICE = "cuda"  # Use CUDA
DEVICE_ID = "0"  # CUDA device ID. It is empty if not set
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE  # Combine the CUDA device information

# Function to clear the GPU memory
def torch_gc():
    if torch.cuda.is_available():  # Check whether CUDA is available
        with torch.cuda.device(CUDA_DEVICE):  # Specify the CUDA device
            torch.cuda.empty_cache()  # Clear the CUDA cache
            torch.cuda.ipc_collect()  # Collect CUDA memory fragments

# Create the FastAPI application
app = FastAPI()

# Endpoint that handles POST requests
@app.post("/")
async def create_item(request: Request):
    global model, tokenizer  # Declare global variables to use the model and tokenizer inside the function
    json_post_raw = await request.json()  # Get the JSON data of the POST request
    json_post = json.dumps(json_post_raw)  # Convert the JSON data to a string
    json_post_list = json.loads(json_post)  # Convert the string to a Python object
    prompt = json_post_list.get('prompt')  # Get the prompt from the request
    history = json_post_list.get('history')  # Get the history from the request
    max_length = json_post_list.get('max_length')  # Get the max length from the request
    top_p = json_post_list.get('top_p')  # Get the top_p parameter from the request
    temperature = json_post_list.get('temperature')  # Get the temperature parameter from the request
    # Call the model to generate a chat reply
    response, history = model.chat(
        tokenizer,
        prompt,
        history=history,
        max_length=max_length if max_length else 2048,  # Default to 2048 if max length is not provided
        top_p=top_p if top_p else 0.7,  # Default to 0.7 if top_p is not provided
        temperature=temperature if temperature else 0.95  # Default to 0.95 if temperature is not provided
    )
    now = datetime.datetime.now()  # Get the current time
    time = now.strftime("%Y-%m-%d %H:%M:%S")  # Format the time as a string
    # Build the response JSON
    answer = {
        "response": response,
        "history": history,
        "status": 200,
        "time": time
    }
    # Build the log information
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(response) + '"'
    print(log)  # Print the log
    torch_gc()  # Clear the GPU memory
    return answer  # Return the response

# Main function entry
if __name__ == '__main__':
    # Load the pretrained tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/ZhipuAI/chatglm3-6b", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("/root/autodl-tmp/ZhipuAI/chatglm3-6b", trust_remote_code=True).to(torch.bfloat16).cuda()
    model.eval()  # Set the model to evaluation mode
    # Start the FastAPI application
    # Port 6006 lets you map the AutoDL port to the local machine and use the API locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the application on the specified port and host
```

## API Deployment

Enter the commands below in the terminal to start the `api` service.

```shell
cd /root/autodl-tmp
python api.py
```

It deploys on port 6006 by default and is called with the POST method. You can call it with `curl`, as shown below:
```shell
curl -X POST "http://127.0.0.1:6006" \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "你好", "history": []}'
```
The example call result is shown below.

![Screenshot of the curl call result](/images/chatglm/image-7.webp)

You can also call it with the requests library in Python, as shown below:

```python
import requests
import json

def get_completion(prompt):
    headers = {'Content-Type': 'application/json'}
    data = {"prompt": prompt, "history": []}
    response = requests.post(url='http://127.0.0.1:6006', headers=headers, data=json.dumps(data))
    return response.json()['response']

if __name__ == '__main__':
    print(get_completion('你好'))
```

The returned value is shown below:

```json
{
"response": "你好👋！我是人工智能助手 ChatGLM3-6B，很高兴见到你，欢迎问我任何问题。",
"history": [{"role": "user", "content": "你好"}, {"role": "assistant", "metadata": "", "content": "你好👋！我是人工智能助手 ChatGLM3-6B，很高兴见到你，欢迎问我任何问题。"}],
"status": 200,
"time": "2023-11-28 11:16:06"
}
```
The call result is shown below.

![Screenshot of the Python requests call result](/images/chatglm/image-8.webp)
