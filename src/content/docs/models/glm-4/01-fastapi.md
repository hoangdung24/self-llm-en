---
title: "GLM-4-9B-chat FastAPI Deployment and Serving"
description: "Deploy GLM-4-9B-chat as a FastAPI service and call it with curl or Python requests."
---

## Environment Setup

On the [AutoDL](https://www.autodl.com/) platform, rent a machine with a 3090 or similar GPU that has 24 GB of video memory. Select the image `PyTorch`-->`2.1.0`-->`3.10(ubuntu22.04)`-->`12.1` as shown below.

![AutoDL image selection showing PyTorch 2.1.0, Python 3.10, and CUDA 12.1](/images/glm-4/image01-1.webp)

Next, open the `JupyterLab` of the server you just rented. Open a terminal inside it to configure the environment, download the model, and run the `demo`.

Change the pip source and install the dependencies.

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install fastapi==0.104.1
pip install uvicorn==0.24.0.post1
pip install requests==2.25.1
pip install modelscope==1.9.5
pip install transformers==4.41.2
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
pip install tiktoken==0.7.0
```

> Some users may hit problems while configuring the environment. We prepared a GLM-4 environment image on the AutoDL platform. This image fits the GLM-4 deployment environment that this tutorial needs. Click the link below to create an AutoDL example directly. vLLM requires a high torch version. A higher version supports more models and gives better results, so we build a fresh image. **https://www.codewithgpu.com/i/datawhalechina/self-llm/GLM-4**

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first parameter is the model name. The `cache_dir` parameter is the download path for the model.

Create a `download.py` file under `/root/autodl-tmp` and put the content below in it. Save the file after you paste the code, as shown below. Then run `python /root/autodl-tmp/download.py` to start the download. The model size is 18 GB, and the download takes about 10 to 20 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('ZhipuAI/glm-4-9b-chat', cache_dir='/root/autodl-tmp', revision='master')
```

The terminal output shown below means the download succeeded.

![Terminal output showing the GLM-4 model download succeeded](/images/glm-4/image01-2.webp)

## Code Preparation

Create an `api.py` file under `/root/autodl-tmp` and put the content below in it. Save the file after you paste the code. The code below has detailed comments. If something is not clear, open an issue.

```python
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn
import json
import datetime
import torch

# Set device parameters
DEVICE = "cuda"  # Use CUDA
DEVICE_ID = "0"  # CUDA device ID, empty if not set
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE  # Combine CUDA device info

# Function to clean up GPU memory
def torch_gc():
    if torch.cuda.is_available():  # Check if CUDA is available
        with torch.cuda.device(CUDA_DEVICE):  # Specify the CUDA device
            torch.cuda.empty_cache()  # Clear the CUDA cache
            torch.cuda.ipc_collect()  # Collect CUDA memory fragments

# Create the FastAPI app
app = FastAPI()

# Endpoint that handles POST requests
@app.post("/")
async def create_item(request: Request):
    global model, tokenizer  # Declare global variables so the function can use the model and tokenizer
    json_post_raw = await request.json()  # Get the JSON data of the POST request
    json_post = json.dumps(json_post_raw)  # Convert the JSON data to a string
    json_post_list = json.loads(json_post)  # Convert the string to a Python object
    prompt = json_post_list.get('prompt')  # Get the prompt from the request
    history = json_post_list.get('history')  # Get the history from the request
    max_length = json_post_list.get('max_length')  # Get the max length from the request
    top_p = json_post_list.get('top_p')  # Get the top_p parameter from the request
    temperature = json_post_list.get('temperature')  # Get the temperature parameter from the request
    # Call the model to generate the reply
    response, history = model.chat(
        tokenizer,
        prompt,
        history=history,
        max_length=max_length if max_length else 2048,  # Use 2048 by default if max length is not given
        top_p=top_p if top_p else 0.7,  # Use 0.7 by default if top_p is not given
        temperature=temperature if temperature else 0.95  # Use 0.95 by default if temperature is not given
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
    # Build the log message
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(response) + '"'
    print(log)  # Print the log
    torch_gc()  # Run GPU memory cleanup
    return answer  # Return the response

# Main entry point
if __name__ == '__main__':
    # Load the pretrained tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/ZhipuAI/glm-4-9b-chat", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "/root/autodl-tmp/ZhipuAI/glm-4-9b-chat",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )
    model.eval()  # Set the model to evaluation mode
    # Start the FastAPI app
    # Port 6006 lets you map the AutoDL port to your local machine and use the api locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the app on the given port and host
```

## API Deployment

Enter the command below in the terminal to start the `api` service.

```shell
cd /root/autodl-tmp
python api.py
```

The terminal output below means the `api` service started successfully.

![Terminal output showing the GLM-4 api service started on port 6006](/images/glm-4/image01-3.webp)

The service deploys on port 6006 by default and is called with the POST method. You can open another terminal and call it with `curl`, as shown below:

```shell
curl -X POST "http://127.0.0.1:6006" \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "你好", "history": []}'
```

The returned value is shown below:

```json
{
  "response":"你好👋！我是人工智能助手，很高兴见到你，有什么可以帮助你的吗？",
  "history":[{"role":"user","content":"你好"},{"role":"assistant","metadata":"","content":"你好👋！我是人工智能助手，很高兴见到你，有什么可以帮助你的吗？"}],
  "status":200,
  "time":"2024-06-05 14:01:23"
}
```

The result of the example call is shown below:

![curl call to the GLM-4 api and the returned JSON response](/images/glm-4/image01-4.webp)

You can also call it with the `requests` library in Python, as shown below:

```python
import requests
import json

def get_completion(prompt):
    headers = {'Content-Type': 'application/json'}
    data = {"prompt": prompt, "history": []}
    response = requests.post(url='http://127.0.0.1:6006', headers=headers, data=json.dumps(data))
    return response.json()['response']

if __name__ == '__main__':
    print(get_completion('你好，讲个幽默小故事'))
```

The call result is shown below:

![Python requests call to the GLM-4 api and its output](/images/glm-4/image01-5.webp)

> If you see the error below while using this tutorial
>
>`AttributeError: 'ChatGLMForConditionalGeneration' object has no attribute 'chat'`
>
> Cause: the ChatGLMForConditionalGeneration model object has no chat method. GLM4 updated its code, and the chat method was replaced by the generate method.
>
> Solution: see https://github.com/datawhalechina/self-llm/issues/249#issuecomment-2417277381
