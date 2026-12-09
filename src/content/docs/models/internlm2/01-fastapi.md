---
title: "InternLM2-7B-chat FastAPI Deployment"
description: "Deploy InternLM2-7B-chat behind a FastAPI HTTP endpoint and call it with curl or Python requests."
---

InternLM2 is the second generation of the Shusheng Puyu large model. It releases open source 7 billion parameter base and chat models for practical use, called InternLM2-Chat-7B. The model has these features:

- It effectively supports an extra long context of 200 thousand words. The model nearly perfectly performs long text "needle in a haystack" on a 200 thousand word input. Its performance on long text tasks such as LongBench and L-Eval also reaches the leading level among open source models. You can try the 200 thousand word extra long context inference with LMDeploy.
- Overall performance improves in all areas. Each capability dimension improves fully compared to the previous generation. Gains in reasoning, math, code, chat experience, instruction following, and creative writing are especially notable. Overall performance reaches the leading level of open source models of the same size. On key capability tests, InternLM2-Chat-20B can match or even exceed ChatGPT (GPT-3.5).
- Code interpreter and data analysis. With a code interpreter, InternLM2-Chat-20B can reach a level similar to GPT-4 on GSM8K and MATH. Based on strong abilities in math and tools, InternLM2-Chat provides practical data analysis.
- Upgraded tool calling. Based on stronger and more general instruction understanding, tool selection, and result reflection, the new model supports building complex agents more reliably. It supports effective multi turn calls to tools and completes complex tasks.

## Environment preparation

Rent a machine with a 3090 or similar GPU with 24G of memory on the Autodl platform. In the image selection, choose PyTorch-->2.0.0-->3.8(ubuntu20.04)-->11.8 (any version above 11.3 works), as shown below.
Next, open the JupyterLab of the server you just rented, and open a terminal to start environment setup, model download, and the run demo.

![Screenshot of the machine configuration options](/images/internlm2/1.webp)

Change the pip source to speed up downloads, then install the dependency packages.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install fastapi==0.104.1
pip install uvicorn==0.24.0.post1
pip install requests==2.25.1
pip install modelscope==1.11.0
pip install transformers==4.37.0
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
pip install transformers_stream_generator==0.0.4
pip install protobuf
```

## Model download

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path of the model.

Create a model_download.py file in the /root/autodl-tmp path and enter the content below. Save the file right after pasting, as shown below. Then run `python /root/autodl-tmp/model_download.py` to start the download. The model is 14GB in size, and the download takes about 2 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('Shanghai_AI_Laboratory/internlm2-chat-7b', cache_dir='/root/autodl-tmp', revision='master')
```

## Code preparation

Create an api.py file in the /root/autodl-tmp path and enter the content below. Save the file right after pasting. The code below has very detailed comments. If you do not understand something, feel free to open an issue.

```python
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import uvicorn
import json
import datetime
import torch

# Set the device parameters
DEVICE = "cuda"  # Use CUDA
DEVICE_ID = "0"  # CUDA device ID. If not set, it is empty
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE  # Combine the CUDA device info

# Function to clean GPU memory
def torch_gc():
    if torch.cuda.is_available():  # Check whether CUDA is available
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
    
    response, history = model.chat(tokenizer, prompt, history=[])
    
    now = datetime.datetime.now()  # Get the current time
    time = now.strftime("%Y-%m-%d %H:%M:%S")  # Format the time as a string
    # Build the response JSON
    answer = {
        "response": response,
        "status": 200,
        "time": time
    }
    # Build the log info
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(response) + '"'
    print(log)  # Print the log
    torch_gc()  # Run GPU memory cleanup
    return answer  # Return the response

# Main function entry
if __name__ == '__main__':
    # Load the pretrained tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("Shanghai_AI_Laboratory/internlm2-chat-7b", trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("Shanghai_AI_Laboratory/internlm2-chat-7b", torch_dtype=torch.float16, trust_remote_code=True).cuda()
    model = model.eval()

    # Start the FastAPI app
    # Port 6006 lets you map the autodl port to your local machine, so you can use the api locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the app on the given port and host
```

## API deployment

Enter the command below in the terminal to start the api service:

```shell  
cd /root/autodl-tmp
python api.py
```

After loading finishes, the message below means it worked.

![Screenshot of the api service loading log](/images/internlm2/2.webp)

By default it is deployed on port 6006 and called with the POST method. You can call it with curl, as shown below:

```shell
curl -X POST "http://127.0.0.1:6006" \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "你好"}'
```

You can also call it with the requests library in python, as shown below:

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

The return value you get is shown below:

```json
{"response":"你好！有什么我可以帮助你的吗？","status":200,"time":"2024-02-05 18:08:19"}
```

![Screenshot of the api call result](/images/internlm2/3.webp)
