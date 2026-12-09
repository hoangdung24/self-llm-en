---
title: "Qwen3-8B AMD Deployment and Serving"
description: "Deploy and serve Qwen3-8B on AMD hardware with the Lemonade SDK, then test it and build a FastAPI service."
---

## Base environment preparation

The base environment for this page is:

```
----------------
Windows11
CPU AI 395
内存 128G
----------------
```

> Make sure of the AMD chip version. AI 395 and AI 370 are supported at the moment.

Download lemonade-server and install it.

![Lemonade Server download page](/images/qwen3/11-01.webp)
> NPU needs a Windows 11 computer with an AMD Ryzen AI 300 series chip and the driver installed. Download and install the NPU driver first, then continue.

First, change the `pip` source to speed up downloads, then install the dependency packages.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install -U huggingface_hub
pip install lemonade-sdk[dev]
```

## Model download

Enter the config below in Windows Powershell to set the mirror site.
 > $env:HF_ENDPOINT = "https://hf-mirror.com"

Use the `snapshot_download` function in `huggingface_hub` to download the model. The first parameter is the model name. The `cache_dir` parameter is the model download path.

Create a `model_download.py` file and put the content below in it. Save the file after you paste the code, as the figure shows. Then run `python download_model.py amd/Qwen3-8B-awq-quant-onnx-hybrid "C:\Users\aup\.cache\huggingface\hub\models--amd--Qwen3-8B-awq-quant-onnx-hybrid"` to start the download.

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
        repo_id: model repo ID, for example "amd/Qwen3-8B-awq-quant-onnx-hybrid"
        local_dir: local save directory. If None, use the default cache directory
        resume_download: whether to support resume of the download
    """
    print(f"开始下载模型: {repo_id}")  # "Start downloading model:"
    print(f"保存位置: {local_dir if local_dir else '默认缓存目录'}")  # "Save location:" / "default cache directory"
    
    try:
        # If a local directory is set, use it; otherwise use the default cache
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
        
        print(f"\n✓ 模型下载完成！")  # "✓ Model download finished!"
        print(f"保存路径: {downloaded_path}")  # "Save path:"
        return downloaded_path
        
    except Exception as e:
        print(f"\n✗ 下载失败: {str(e)}")  # "✗ Download failed:"
        raise

if __name__ == "__main__":
    import sys
    
    # The model downloaded by default
    repo_id = "amd/Qwen3-8B-awq-quant-onnx-hybrid"
    
    # If a command line argument is given, use it as the model ID
    if len(sys.argv) > 1:
        repo_id = sys.argv[1]
    
    # Optional: set a local save directory
    local_dir = None
    if len(sys.argv) > 2:
        local_dir = sys.argv[2]
    
    download_model(repo_id, local_dir)


```

## Start the service
> Type Lemonade Server in the menu bar to start it, and click the matching icon in the menu.

![Lemonade Server icon in the Windows menu bar](/images/qwen3/11-02.webp)

Then select the matching model to start. It serves an OpenAI-compatible service endpoint.


![Selecting the Qwen3 model in Lemonade Server](/images/qwen3/11-03.webp)

## Service test

Create a `test.py` file and put the content below in it. Save the file after you paste the code. The code has detailed comments. If you do not understand a part, open an issue.
```python
#!/usr/bin/env python
"""
A minimal API test script
It fully mimics a curl request
"""
import requests

# Send a POST request (fully matches the curl command)
response = requests.post(
    "http://localhost:8000/api/v1/chat/completions",
    headers={"Content-Type": "application/json"},
    json={
        "model": "Qwen3-8B-Hybrid",
        "messages": [{"role": "user", "content": "Hello!"}]
    }
)

# Print the response
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")


```
The returned result is below.
![Response from the Lemonade Server chat completion test](/images/qwen3/11-04.webp)


## Code preparation

We can also build an API service with the Lemonade API for other applications to call. Create an `api.py` file and put the content below in it. Save the file after you paste the code. The code has detailed comments. If you do not understand a part, open an issue.
```python
from fastapi import FastAPI, Request
from contextlib import asynccontextmanager
from threading import Thread, Event
from transformers import StoppingCriteriaList
from lemonade.tools.server.serve import StopOnEvent
from lemonade.api import from_pretrained
from lemonade.tools.oga.utils import OrtGenaiStreamer
import uvicorn
import json
import datetime
import logging
import queue
import uuid
import asyncio

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model variables
model = None
tokenizer = None

# Task queue and result dictionary
task_queue = queue.Queue()
result_dict = {}
worker_thread = None
worker_running = False

# --- Model load logic ---
def load_models():
    global model, tokenizer
    try:
        logger.info("正在加载模型...")  # "Loading model..."
        model, tokenizer = from_pretrained(
            "amd/Qwen3-8B-awq-quant-onnx-hybrid",
            recipe="oga-hybrid",
        )
        logger.info("模型加载完成")  # "Model load finished"
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")  # "Model load failed:"
        raise

# --- Worker thread function ---
def worker_thread_func():
    """Long-running worker thread that gets tasks from the queue and processes them"""
    global model, tokenizer, task_queue, result_dict, worker_running
    
    logger.info("工作线程已启动")  # "Worker thread started"
    worker_running = True
    
    while worker_running:
        try:
            # Get a task from the queue (blocking wait)
            task = task_queue.get(timeout=1.0)
            
            if task is None:  # Stop signal received
                break
            
            task_id, prompt_text, max_new_tokens = task
            
            try:
                # Use the inference way from chat.py
                input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids
                
                # Use a streaming generator to collect the full response
                streamer = OrtGenaiStreamer(tokenizer)
                stop_event = Event()
                stopping_criteria = StoppingCriteriaList([StopOnEvent(stop_event)])
                
                generation_kwargs = {
                    "input_ids": input_ids,
                    "streamer": streamer,
                    "max_new_tokens": max_new_tokens,
                    "stopping_criteria": stopping_criteria,
                }
                
                # Create a child thread in the worker thread to run generate
                # The streamer must be read in another thread, while generate runs in the child thread
                generate_thread = Thread(target=model.generate, kwargs=generation_kwargs)
                generate_thread.start()
                
                # Collect the full response in the worker thread (read from the streamer)
                response = ""
                for new_text in streamer:
                    response += new_text
                
                # Wait for the generate thread to finish
                generate_thread.join()
                
                # Store the result in the result dictionary
                result_dict[task_id] = {
                    "success": True,
                    "response": response
                }
                
            except Exception as e:
                logger.error(f"处理任务 {task_id} 时出错: {str(e)}")  # "Error while processing task {task_id}:"
                result_dict[task_id] = {
                    "success": False,
                    "error": str(e)
                }
            
            # Mark the task done
            task_queue.task_done()
            
        except queue.Empty:
            # Queue is empty, continue the loop
            continue
        except Exception as e:
            logger.error(f"工作线程错误: {str(e)}")  # "Worker thread error:"
            continue
    
    logger.info("工作线程已停止")  # "Worker thread stopped"

# --- FastAPI app ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker_thread, worker_running
    
    try:
        load_models()
        
        # Start the worker thread
        worker_thread = Thread(target=worker_thread_func, daemon=True)
        worker_thread.start()
        logger.info("工作线程已启动")  # "Worker thread started"
        
        yield
        
    except Exception as e:
        logger.error(f"服务初始化失败: {str(e)}")  # "Service init failed:"
        raise
    finally:
        # Stop the worker thread
        worker_running = False
        if worker_thread and worker_thread.is_alive():
            task_queue.put(None)  # Send the stop signal
            worker_thread.join(timeout=5)
            logger.info("工作线程已停止")  # "Worker thread stopped"

app = FastAPI(lifespan=lifespan)

# Endpoint that handles POST requests
@app.post("/")
async def create_item(request: Request):
    global task_queue, result_dict  # Declare the global variables
    
    json_post_raw = await request.json()  # Get the JSON data of the POST request
    json_post = json.dumps(json_post_raw)  # Convert the JSON data to a string
    json_post_list = json.loads(json_post)  # Convert the string to a Python object
    prompt = json_post_list.get('prompt')  # Get the prompt from the request
    history = json_post_list.get('history', [])  # Get the history from the request
    max_new_tokens = json_post_list.get('max_new_tokens', 1024)  # Get the maximum token count, default 1024

    # Build the prompt text (handle the history)
    if history:
        conversation_text = ""
        for item in history:
            if isinstance(item, list) and len(item) == 2:
                user_msg, assistant_msg = item
                conversation_text += f"User: {user_msg}\nAssistant: {assistant_msg}\n"
        prompt_text = f"{conversation_text}User: {prompt}\nAssistant:"
    else:
        prompt_text = prompt

    try:
        # Generate a unique task ID
        task_id = str(uuid.uuid4())
        
        # Put the task into the queue
        task_queue.put((task_id, prompt_text, max_new_tokens))
        logger.info(f"任务 {task_id} 已加入队列")  # "Task {task_id} added to the queue"
        
        # Wait for the result (poll the result dictionary)
        max_wait_time = 300  # Maximum wait time (seconds)
        wait_interval = 0.1  # Poll interval (seconds)
        elapsed_time = 0
        
        while task_id not in result_dict:
            if elapsed_time >= max_wait_time:
                raise TimeoutError(f"任务 {task_id} 超时")  # "Task {task_id} timed out"
            await asyncio.sleep(wait_interval)
            elapsed_time += wait_interval
        
        # Get the result
        result = result_dict.pop(task_id)
        
        if result["success"]:
            response = result["response"]
            now = datetime.datetime.now()  # Get the current time
            time = now.strftime("%Y-%m-%d %H:%M:%S")  # Format the time as a string
            # Build the response JSON
            answer = {
                "response": response,
                "status": 200,
                "time": time
            }
            # Build the log message
            log = "[" + time + "] " + '", prompt:"' + prompt_text + '", response:"' + repr(response) + '"'
            logger.info(log)  # Print the log
            return answer  # Return the response
        else:
            raise Exception(result.get("error", "未知错误"))  # "unknown error"
        
    except Exception as e:
        logger.error(f"处理请求时出错: {str(e)}")  # "Error while handling the request:"
        now = datetime.datetime.now()
        time = now.strftime("%Y-%m-%d %H:%M:%S")
        return {
            "response": f"错误: {str(e)}",  # "Error:"
            "status": 500,
            "time": time
        }

# Main function entry
if __name__ == '__main__':
    # The model load is done automatically in lifespan
    # Start the FastAPI app
    # Port 6006 can map the autodl port to local, so you can use the api locally
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)  # Start the app on the given port and host
```
