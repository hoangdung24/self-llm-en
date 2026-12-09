---
title: "Gemma 3 4b-it FastAPI Deployment and Serving"
description: "Serve the Gemma 3 4b-it model with FastAPI, send text and image requests, and read the responses."
---

## Environment setup

The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This page assumes that the learner has installed the PyTorch (CUDA) environment above. Install it first if it is missing.

First, switch `pip` to a mirror for faster downloads. Then install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Switch the pypi mirror to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install requests==2.32.3
pip install fastapi==0.115.8
pip install uvicorn==0.34.0
pip install git+https://github.com/huggingface/transformers@v4.49.0-Gemma-3
pip install huggingface-hub==0.28.1
pip install accelerate==1.3.0
pip install modelscope==1.22.3
```

> Some students run into problems when they set up the environment. For them we prepared a gemma-3-4b-it image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-gemma3***

## Model download

Use the `snapshot_download` function in `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the model download path.

Create a `model_download.py` file and paste the content below into it. Save the file promptly after you paste the code, as shown in the image. Then run `python model_download.py` to start the download.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('LLM-Research/gemma-3-4b-it', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your model download path.

## Code preparation

Create an `api.py` file and paste the content below into it. Save the file promptly after you paste the code. The code has detailed comments. If you have questions, open an issue.

```python
# api.py
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field, validator
from typing import List, Literal, Union
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
import torch
import time
import logging
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model variables

# Set device parameters
DEVICE = "cuda"  # Use CUDA
DEVICE_ID = "0"  # CUDA device ID. Leave empty if it is not set.
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE  # Combine the CUDA device information

model = None
processor = None
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# Function to clean up GPU memory
def torch_gc():
    if torch.cuda.is_available():  # Check whether CUDA is available
        with torch.cuda.device(CUDA_DEVICE):  # Select the CUDA device
            torch.cuda.empty_cache()  # Clear the CUDA cache
            torch.cuda.ipc_collect()  # Collect the CUDA memory fragments
            
# --- Pydantic model definitions ---
class ContentItem(BaseModel):
    type: Literal["text", "image"]
    text: str = Field(None, description="Text content (required when type is text)")
    image: str = Field(None, description="Image URL or base64 string (required when type is image)")

    @validator('*', pre=True)
    def validate_content(cls, v, values):
        if values.get('type') == 'text' and not v:
            raise ValueError("A text type must provide the text field")
        if values.get('type') == 'image':
            if not (v.startswith(('http://', 'https://', 'data:image'))):
                raise ValueError("The image must be a valid URL or a base64 encoded string")
        return v

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: List[ContentItem]

class ProcessRequest(BaseModel):
    messages: List[Message] = Field(..., min_items=1, description="Conversation history")
    max_new_tokens: int = Field(1000, ge=10, le=4096, description="Maximum number of generated tokens")

class ProcessResponse(BaseModel):
    response: str
    status: int
    time: int
    processing_time: float
    tokens_generated: int

# --- Model loading logic ---
def load_models():
    global model, processor
    try:
        logger.info("Loading the model...")
        model_id = "LLM-Research/gemma-3-4b-it"
        
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16
        ).eval()
        
        logger.info("Loading the processor...")
        processor = AutoProcessor.from_pretrained(model_id)
        logger.info("Model loaded")
    except Exception as e:
        logger.error(f"Model loading failed: {str(e)}")
        raise

# --- FastAPI application ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_models()
        yield
    except Exception as e:
        logger.error(f"Service initialization failed: {str(e)}")
        raise

app = FastAPI(lifespan=lifespan)

@app.post("/chat/completions", response_model=ProcessResponse)
async def generate_response(request: ProcessRequest):
    start_time = time.time()
    
    try:
        # Build the message format
        processed_messages = []
        system_prompt = DEFAULT_SYSTEM_PROMPT
        
        # Extract or replace the system prompt
        for msg in request.messages:
            if msg.role == "system":
                system_prompt = " ".join([item.text for item in msg.content if item.type == "text"])
            else:
                processed_messages.append(msg.dict())

        # Build the final message structure and process the images
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            *processed_messages
        ]
 
        # Prepare the model input
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True
        ).to(model.device, dtype=torch.bfloat16)

        # Generate the response
        input_len = inputs["input_ids"].shape[-1]

        max_token_num = 4096
        if max_token_num >= int(request.max_new_tokens):
            max_token_num = int(request.max_new_tokens)
        with torch.inference_mode():
            generation = model.generate(
                **inputs,
                max_new_tokens=max_token_num,
                do_sample=False
            )
        generated = generation[0][input_len:]

        # Decode the result
        decoded = processor.decode(generated, skip_special_tokens=True)

        return ProcessResponse(
            response=decoded,
            status=200,
            time=int(time.time()),
            processing_time=time.time() - start_time,
            tokens_generated=len(generated)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"An error occurred while processing the request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    
    uvicorn.run(app, host="0.0.0.0", port=6006)
```

> Note: remember to change `model_id` to your model download path.

## API deployment

Enter the command below in the terminal to start the API service:

```shell
python api.py
```

When loading finishes, the message below means success.

![FastAPI service started successfully](/images/gemma3/01-1.webp)

The service runs on port 6006 by default and is called with the POST method. You can call it with curl, as shown below:

```shell
curl -X POST "http://127.0.0.1:6006/chat/completions" \
     -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user","content": [{"type": "image", "image": "http://gips3.baidu.com/it/u=1821127123,1149655687&fm=3028&app=3028&f=JPEG&fmt=auto?w=720&h=1280"},{"type": "text", "text": "请描述图片中的详情信息"}]}],"max_new_tokens": 4096}'
```

You can also call it with the `requests` library in Python, as shown below:

```python
import requests
import json

def get_completion():
    headers = {'Content-Type': 'application/json'}
    data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "http://gips3.baidu.com/it/u=1821127123,1149655687&fm=3028&app=3028&f=JPEG&fmt=auto?w=720&h=1280"},
                    {"type": "text", "text": "请描述图片中的详情信息"}
                ]
            }
        ],
        "max_new_tokens": 4096
    }
    response = requests.post(url='http://127.0.0.1:6006/chat/completions', headers=headers, data=json.dumps(data))
    return response.json()['response']

if __name__ == '__main__':
    print(get_completion())
```

The returned value is shown below:

```json
{
	"response": "Here's a detailed description of the images you sent:\n\n**Image 1 & 2 (Identical Images)**\n\n**Overall Impression:** Both images are highly stylized and appear to be digitally created product shots. They have a vibrant, almost surreal quality, with a focus on color and texture.\n\n**Main Subject:** The central element is a bottle of pink, sparkling fruit juice labeled \"Mila Ani.\" The bottle has a simple, clear glass design with a red cap. The label is white with a stylized, slightly curved font.\n\n**Surrounding Fruits:** The bottle is surrounded by a collection of fresh, brightly colored fruits. These include:\n\n*   **Strawberries:** Several bright red strawberries are scattered around the bottle.\n*   **Green Apples:**  A few green apples are present, adding a contrasting color.\n*   **Yellow Watermelon:** A slice of yellow watermelon is prominently featured.\n*   **Lime:** A lime is visible, adding a touch of green.\n*   **Pink Guava:** A pink guava is also included.\n\n**Background:** The background is a solid, bright turquoise blue.\n\n**Lighting & Style:** The lighting is soft and even, creating a slightly glossy effect on the fruits and bottle. The overall style is reminiscent of a still life painting, but with a modern, digital twist.\n\n**Text:** The bottom right corner of both images contains the text \"Ai 创作\" (Ai Creation), indicating that the image was likely generated using artificial intelligence.\n\n**In summary, these images are a visually appealing and creative advertisement for a fruit juice product, utilizing a vibrant color palette and a surreal composition.**\n\nDo you want me to zoom in on a specific detail or analyze any aspect of the images in more detail?",
	"status": 200,
	"time": 1742035825,
	"processing_time": 15.759164810180664,
	"tokens_generated": 364
}
```
![The result of the image description request](/images/gemma3/01-2.webp)

## The message types that are supported

### 01. Plain text conversation
```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "帮我写一份科幻小说的大纲！"}
      ]
    }
  ],
  "max_new_tokens": 4096
}
```

### 02. Plain text plus an image URL
```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "http://gips3.baidu.com/it/u=1821127123,1149655687&fm=3028&app=3028&f=JPEG&fmt=auto?w=720&h=1280"},
        {"type": "text", "text": "请描述图片中的详情信息"}
      ]
    }
  ],
  "max_new_tokens": 4096
}
```

### 03. Plain text plus image Base64 data
```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "http://gips3.baidu.com/it/u=1821127123,1149655687&fm=3028&app=3028&f=JPEG&fmt=auto?w=720&h=1280"},
        {"type": "image", "image": "data:image/png;base64,UklGRjilAABXRUJQVlA4ICylAACQeAOdASrQAgAFPnk8mUmkrSstJBJZmaAPCWVu0W2Yd8dHNtvNXSezZve0katcLvBqQW36368kLa6f3OGzmZ3RcZ/PP3X5qf4H4F+Q+/r4B+K/zX/B/w3y4f6/Lb3D/z+cz0x/5f87+ZPzL/63rk/pX+8/+HuE/q9+xP+09uz9pPgP+8nqa/b/1cP+x+73v2/vX5Vf8D5KP7B/z/XE9Yj/B+qN+5np5e1B/X//H6Yn//7P/o7/I//D5+fmPYv+ZffP8/1i8Y/uv+l5rfdF+166f8nw3/Xv7P0Eciu56Af+r/4bzovyvPT99/23sCfrh6reLB+J/8/sGf1L/W+sd/xebH9k/5fsMdN8YBR+DABgTtzVzFhQT+sNkgxBPQstN2LSesuBcBgP94xMxNyA9nBVBsbRouh+PGDben31gTh/CaQyzUeP773K4t0H6dewVBH1h4HQPHp8Ns4Nmhh5AOlYVkREGInMQESwgCMz91CXNMffQzQVAfzoW6q5xmAT8uCJNe9HgewLCeyn5L5F8JzDpFtVG/+rhISXrkp/MvQxjBxfjCjcfN8J+SPkIDLi6gw4dtwYatYt6/yocowD1nSig4pzCCurE5hqad7lIHDXrE5fhFIhn6ShjE4JzN1O6x11aBP4i0cn+Y7M9vhTOtYRdn0vWU5JhqaESaq1NHrWU++Ei5IMQqsyl1QHN4fMbb0RPc+ISLVAPDeEDU9OrNBWCEXgzsL83wqytYbG7NCJNV/j5CDiWJy89tNaWayD9x8J0/qf/wV7yR+SEpd5JqAaseiqI3Qovay0ST8gKQqBe25QZdVeX0JOsUIMKaejungKAvb5cq8HoDFRD4MWnGTtPS3GMsco7cWs92TQSWiK5KCwJo2H3oVufrOWIMI+JSllRyaQKhk9eFo2s7dIJAy3YCMY+GciZe9OpTChqheYqFfLp1jlklDNb0JcKM/Ddnmyfd+6kaSfkiOgZh+PgPQ7stEfvMGkQyZ18+kp2MNIybBqSGwyt5zWA+iMaqYhaFOOQM1e7cekflQ614HrkyUQxUfdyAtxQxYw57tlG7nIW6irs2Onl1EEXwiKeWZDhlIPcOJ1z5Cbauhbez3zGTS681ryhe6MtC3+YykKrU0JEM/CbhgxXX1zY5HxUElUNYcX3Bj7kMnEiPkIGYA6luntGBl81j9NgBa6gDbGSkFV9LE5hrfyaiCQRH+5QYENMRBGntckR9ab/ywmvhLZYu6zJ0w1OQwygUZgA0TcrNWYbcROkJU4swO3b3ZuWLN6Cbj9gfNHW1815g+aoOpZUclPwnMNRzCxCDyODW/rN9UzKuLR/rN4H2yIknURuxPZRkL+IhGsoR8Q8Cxyb6cyj+4em3hq16xHxMuge8A2hzL27QzCo5xcuwxCbp/26gZUy8LM1wd/vebsGXKOi4pltiYELwvHGXNAEKBzPpXkau3LIAup8CMvStckSKsqOSn4TmJ9ZtppLXo8qx+MeJYg6Qnzztr1frulEnitsoqfI6H/9QurlBktgySMDUz2r6P4ZqKllSmkUtCfmWej0kzeT3xj9/r1E0Hto00mt7nQbtcGtoxg5p31agRma+unWmY1PPItoe0rnpeDBYqUIk1bCyhJe5J6WJyuRPWAk2d3vXqiSc3sShr7wVvepIbebLDYzo169LfIAPeIAUEpM/8nzcFTdm5jyiXvWHlO08WrU0I+UKI1qglfwm2PoepNFOgECDlsJ5RsVtz9lEd59syxhdjfOUnBhJMjktYDnVrMCjN7fdHYte7nXY7y81YoWy7keMYMN8J96+ke8kgL3VoR3t4CMbYlD1zN5YrNJZpU4jhq4aPRjcfjiCWE6om11pHHicB+R3VS7QYz/8Ivummxxc53s0kNvb2eLeI9kGEfIQE++EUeT3TGHaD3kRg7AH"},
        {"type": "text", "text": "请描述图片的详情信息"}
      ]
    }
  ],
  "max_new_tokens": 4096

}
```

### 04. Plain text plus multiple images (mixed)
```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "data:image/png;base64,UklGRjilAABXRUJQVlA4ICylAACQeAOdASrQAgAFPnk8mUmkrSstJBJZmaAPCWVu0W2Yd8dHNtvNXSezZve0katcLvBqQW36368kLa6f3OGzmZ3RcZ/PP3X5qf4H4F+Q+/r4B+K/zX/B/w3y4f6/Lb3D/z+cz0x/5f87+ZPzL/63rk/pX+8/+HuE/q9+xP+09uz9pPgP+8nqa/b/1cP+x+73v2/vX5Vf8D5KP7B/z/XE9Yj/B+qN+5np5e1B/X//H6Yn//7P/o7/I//D5+fmPYv+ZffP8/1i8Y/uv+l5rfdF+166f8nw3/Xv7P0Eciu56Af+r/4bzovyvPT99/23sCfrh6reLB+J/8/sGf1L/W+sd/xebH9k/5fsMdN8YBR+DABgTtzVzFhQT+sNkgxBPQstN2LSesuBcBgP94xMxNyA9nBVBsbRouh+PGDben31gTh/CaQyzUeP773K4t0H6dewVBH1h4HQPHp8Ns4Nmhh5AOlYVkREGInMQESwgCMz91CXNMffQzQVAfzoW6q5xmAT8uCJNe9HgewLCeyn5L5F8JzDpFtVG/+rhISXrkp/MvQxjBxfjCjcfN8J+SPkIDLi6gw4dtwYatYt6/yocowD1nSig4pzCCurE5hqad7lIHDXrE5fhFIhn6ShjE4JzN1O6x11aBP4i0cn+Y7M9vhTOtYRdn0vWU5JhqaESaq1NHrWU++Ei5IMQqsyl1QHN4fMbb0RPc+ISLVAPDeEDU9OrNBWCEXgzsL83wqytYbG7NCJNV/j5CDiWJy89tNaWayD9x8J0/qf/wV7yR+SEpd5JqAaseiqI3Qovay0ST8gKQqBe25QZdVeX0JOsUIMKaejungKAvb5cq8HoDFRD4MWnGTtPS3GMsco7cWs92TQSWiK5KCwJo2H3oVufrOWIMI+JSllRyaQKhk9eFo2s7dIJAy3YCMY+GciZe9OpTChqheYqFfLp1jlklDNb0JcKM/Ddnmyfd+6kaSfkiOgZh+PgPQ7stEfvMGkQyZ18+kp2MNIybBqSGwyt5zWA+iMaqYhaFOOQM1e7cekflQ614HrkyUQxUfdyAtxQxYw57tlG7nIW6irs2Onl1EEXwiKeWZDhlIPcOJ1z5Cbauhbez3zGTS681ryhe6MtC3+YykKrU0JEM/CbhgxXX1zY5HxUElUNYcX3Bj7kMnEiPkIGYA6luntGBl81j9NgBa6gDbGSkFV9LE5hrfyaiCQRH+5QYENMRBGntckR9ab/ywmvhLZYu6zJ0w1OQwygUZgA0TcrNWYbcROkJU4swO3b3ZuWLN6Cbj9gfNHW1815g+aoOpZUclPwnMNRzCxCDyODW/rN9UzKuLR/rN4H2yIknURuxPZRkL+IhGsoR8Q8Cxyb6cyj+4em3hq16xHxMuge8A2hzL27QzCo5xcuwxCbp/26gZUy8LM1wd/vebsGXKOi4pltiYELwvHGXNAEKBzPpXkau3LIAup8CMvStckSKsqOSn4TmJ9ZtppLXo8qx+MeJYg6Qnzztr1frulEnitsoqfI6H/9QurlBktgySMDUz2r6P4ZqKllSmkUtCfmWej0kzeT3xj9/r1E0Hto00mt7nQbtcGtoxg5p31agRma+unWmY1PPItoe0rnpeDBYqUIk1bCyhJe5J6WJyuRPWAk2d3vXqiSc3sShr7wVvepIbebLDYzo169LfIAPeIAUEpM/8nzcFTdm5jyiXvWHlO08WrU0I+UKI1qglfwm2PoepNFOgECDlsJ5RsVtz9lEd59syxhdjfOUnBhJMjktYDnVrMCjN7fdHYte7nXY7y81YoWy7keMYMN8J96+ke8kgL3VoR3t4CMbYlD1zN5YrNJZpU4jhq4aPRjcfjiCWE6om11pHHicB+R3VS7QYz/8Ivummxxc53s0kNvb2eLeI9kGEfIQE++EUeT3TGHaD3kRg7AH"},
        {"type": "text", "text": "请分别描述所有的图片的详情"}
      ]
    }
  ],
  "max_new_tokens": 4096
}
```
