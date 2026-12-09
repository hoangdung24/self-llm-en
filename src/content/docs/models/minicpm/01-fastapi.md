---
title: "MiniCPM-2B-chat FastAPI Deployment and Serving"
description: "Deploy MiniCPM-2B-chat with FastAPI and serve chat requests over HTTP with curl or Python."
---

## MiniCPM-2B-chat Introduction

MiniCPM is a series of on-device large models released by ModelBest and the Natural Language Processing Lab of Tsinghua University. The main language model MiniCPM-2B has only 2.4 billion (2.4B) non-embedding parameters.

After SFT, MiniCPM is close to Mistral-7B on public comprehensive benchmarks (with better Chinese, math, and code skills). Its overall performance beats Llama2-13B, MPT-30B, Falcon-40B, and other models.
After DPO, on MTBench, the benchmark closest to real user experience, MiniCPM-2B also beats Llama2-70B-Chat, Vicuna-33B, Mistral-7B-Instruct-v0.1, Zephyr-7B-alpha, and many other representative open-source models.
Built on MiniCPM-2B, the on-device multimodal model MiniCPM-V reaches the best overall performance among models of the same scale. It beats existing multimodal models built on Phi-2, and on some benchmarks it matches or beats 9.6B Qwen-VL-Chat.
After Int4 quantization, MiniCPM can run inference on a phone. Its streaming output speed is slightly higher than human speech speed. MiniCPM-V also supports multimodal model deployment on a phone.
One 1080/2080 card can do efficient parameter fine-tuning. One 3090/4090 card can do full parameter fine-tuning. One machine can train MiniCPM continuously, so the cost of secondary development is low.

## Environment Setup
On the autodl platform, rent a machine with a **single 3090 or similar card with 24G** of memory. Select the image PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1 as shown below.
Next, open the JupyterLab of the rented server and open a terminal there to start environment setup, model download, and the run demo.
![Screenshot of the machine configuration options](/images/minicpm/image-1.webp)

Next, open the `JupyterLab` of the rented server and open a terminal there to start environment setup, model download, and running the `demo`.

Change the pip source and install dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install modelscope transformers sentencepiece accelerate fastapi uvicorn requests streamlit 

MAX_JOBS=8 pip install flash-attn --no-build-isolation
```

> Note: the flash-attn install is slow. It takes about ten minutes.

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first parameter is the model name. The `cache_dir` parameter is the model download path.

Create a `download.py` file under `/root/autodl-tmp` and enter the content below. Save the file after you paste the code, as shown below. Then run `python /root/autodl-tmp/download.py` to start the download. The model size is 10 GB, so the download takes about 5 to 10 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('OpenBMB/MiniCPM-2B-sft-fp32', cache_dir='/root/autodl-tmp', revision='master')
```

## Code Preparation 

Create an api.py file under /root/autodl-tmp and enter the content below. Save the file after you paste the code. The code below has detailed comments. If you have any questions, please submit an issue.
```python
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import uvicorn
import json
import datetime
import torch

# Set device parameters
DEVICE = "cuda"  # Use CUDA
DEVICE_ID = "0"  # CUDA device ID. Leave empty if not set.
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE  # Combine CUDA device info

# Function to clear GPU memory
def torch_gc():
    if torch.cuda.is_available():  # Check if CUDA is available
        with torch.cuda.device(CUDA_DEVICE):  # Select the CUDA device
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
    prompt = json_post_list.get('prompt')  # Get the input prompt in the request
    
    # Build the input and set generation parameters such as temperature, top_p, and repetition_penalty. You can modify these.
    responds, history = model.chat(tokenizer, prompt, temperature=0.5, top_p=0.8, repetition_penalty=1.02)    
    now = datetime.datetime.now()  # Get the current time
    time = now.strftime("%Y-%m-%d %H:%M:%S")  # Format the time as a string
    # Build the response JSON
    answer = {
        "response": responds,
        "status": 200,
        "time": time
    }
    # Build the log message
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(responds) + '"'
    print(log)  # Print the log
    torch_gc()  # Run GPU memory cleanup
    return answer  # Return the response

# Main function entry
if __name__ == '__main__':
    torch.manual_seed(0)  # Set the random seed to make results reproducible
    # Define the model path
    path = '/root/autodl-tmp/OpenBMB/MiniCPM-2B-sft-fp32'
    # Load the tokenizer from the model path.
    tokenizer = AutoTokenizer.from_pretrained(path)
    # Load the model from the model path. Set bfloat16 precision to optimize performance and deploy the model to a CUDA GPU. trust_remote_code=True allows loading remote code.
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map='cuda', trust_remote_code=True)

    model.eval()  # Set the model to evaluation mode
    # Start the FastAPI app
    # Port 6006 maps the autodl port to your local machine so you can use the api locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the app on the given port and host
```

## API Deployment

Enter the command below in the terminal to start the api service.
```
cd /root/autodl-tmp
python api.py
```
When loading finishes, the message below means success.
![Terminal output showing the API server started successfully](/images/minicpm/image-3.webp)

The service deploys on port 6006 by default. Call it with POST. You can call it with curl. Use a max_length of 100. A larger value easily blows up GPU memory, and a smaller value easily gives an incomplete answer. Example:
```shell
curl -X POST "http://127.0.0.1:6006" \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "山东省最高的山是哪座山, 它比黄山高还是矮？差距多少？"}'
```
![Screenshot of the curl request and response](/images/minicpm/image-4.webp)
You can also call it with the Python requests library. Example:
```python
import requests
import json

def get_completion(prompt):
    headers = {'Content-Type': 'application/json'}
    data = {"prompt": prompt,"max_length":512}
    response = requests.post(url='http://127.0.0.1:6006', headers=headers, data=json.dumps(data))
    return response.json()['response']

if __name__ == '__main__':
    print(get_completion("山东省最高的山是哪座山, 它比黄山高还是矮？差距多少？"))
```
The returned value is shown below.
