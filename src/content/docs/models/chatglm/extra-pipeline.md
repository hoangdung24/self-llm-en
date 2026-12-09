---
title: "Extra: ChatGLM3-6B Pipeline"
description: "Combine all ChatGLM3-6B deployment steps into one pipeline: Transformer, FastAPI, chat UI, RAG, LoRA, and Code Interpreter."
---

This document combines the first six sections of ChatGLM into a pipeline version. It fixes version mismatch problems in the process and the encoding problem in section 05. The goal is to quickly build an understanding of model deployment.

## Environment Setup

- Model choice: ChatGLM3-6B, model size 14G
- Deployment platform: AutoML, environment with a single 4090 card, 24G VRAM
- Image choice: pytorch 2.1.0 + python 3.10 + cuda 12.1

## Deployment Method
To manage the versions of each module easily, we deploy with uv:
1. Install uv
```shell
curl -LsSf https://astral.sh/uv/install.sh | shsource $HOME/.cargo/env
```

2. Create the project environment

```shell
mkdir -p /root/autodl-tmp/chatglm && cd /root/autodl-tmp/chatglm
```

3. Initialize the virtual environment
```shell
uv venv --python 3.10 chatglm-env
```

4. Activate the virtual environment
```shell
source chatglm-env/bin/activate
```

5. Install requirements.txt
```shell
# Turn on mirror acceleration in AutoDL
source /etc/network_turbo

# One-click install
uv pip install -r requirements.txt
```

## Basic Transformer Deployment

1. Open jupyter and switch the ipykernel. Select the new environment we created.

<div align='center'>
    <img src="/images/chatglm/extra-images/image-1.webp" alt="Screenshot of switching the Jupyter ipykernel to the new environment" width="90%">
    <p>1.jpg</p>
</div>

2. Model download
The model size is 14GB. Download it after turning on mirror acceleration.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('ZhipuAI/chatglm3-6b', cache_dir='/root/autodl-tmp', revision='master')
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-2.webp" alt="Screenshot of the model download in progress" width="90%">
    <p>2.jpg</p>
</div>

3. Import libraries and configure

```python
# Use AutoTokenizer and AutoModelForCausalLM from the 'transformer' library in Hugging Face to load the tokenizer and the chat model
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Use the local path where the model was downloaded to load it
model_dir = '/root/autodl-tmp/ZhipuAI/chatglm3-6b'
print(f"模型路径: {model_dir}")
```

4. Load the tokenizer and the model
```python
# Load the tokenizer locally. trust_remote_code=True allows downloading model weights and related code from the network
print("正在加载分词器...")
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

# Load the model locally. Use the AutoModelForCausalLM class
print("正在加载模型...")
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True)

# Move the model to the GPU to speed it up (if a GPU is available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
model.to(device)

# Use the evaluation mode of the model to produce a chat reply
model.eval()
print("模型加载完成！")
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-3.webp" alt="Screenshot of the tokenizer and model loading" width="90%">
    <p>3.jpg</p>
</div>


5. Chat test
```pyhton
# First turn of the chat
print("=== 第一轮对话 ===")
response, history = model.chat(tokenizer, "你好", history=[])
print(f"用户: 你好")
print(f"ChatGLM: {response}")
print()

# Second turn of the chat
print("=== 第二轮对话 ===")
response, history = model.chat(tokenizer, "请介绍一下你自己", history=history)
print(f"用户: 请介绍一下你自己")
print(f"ChatGLM: {response}")
print()

# Third turn of the chat
print("=== 第三轮对话 ===")
response, history = model.chat(tokenizer, "请帮我使用python语言写一段冒泡排序的代码", history=history)
print(f"用户: 请帮我使用python语言写一段冒泡排序的代码")
print(f"ChatGLM: {response}")
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-4.webp" alt="Screenshot of the multi-turn chat test results" width="90%">
    <p>4.jpg</p>
</div>


## FastAPI Service Deployment

With FastAPI deployment, the local ChatGLM3-6B model becomes a service that any HTTP client can call. Other systems then only need the HTTP interface to use AI abilities.

In AutoDL, run the service in the terminal:
```python
# api.py
from fastapi import FastAPI, Request
from transformers import AutoTokenizer, AutoModelForCausalLM
import uvicorn
import json
import datetime
import torch

# Set the device parameters
DEVICE = "cuda"
DEVICE_ID = "0"
CUDA_DEVICE = f"{DEVICE}:{DEVICE_ID}" if DEVICE_ID else DEVICE

# Create the FastAPI application
app = FastAPI()

# Endpoint that handles POST requests
@app.post("/")
async def create_item(request: Request):
    global model, tokenizer
    json_post_raw = await request.json()
    json_post = json.dumps(json_post_raw)
    json_post_list = json.loads(json_post)
    prompt = json_post_list.get('prompt')
    history = json_post_list.get('history')
    max_length = json_post_list.get('max_length')
    top_p = json_post_list.get('top_p')
    temperature = json_post_list.get('temperature')
    
    # Call the model to generate a chat reply
    response, history = model.chat(
        tokenizer,
        prompt,
        history=history,
        max_length=max_length if max_length else 2048,
        top_p=top_p if top_p else 0.7,
        temperature=temperature if temperature else 0.95
    )
    
    now = datetime.datetime.now()
    time = now.strftime("%Y-%m-%d %H:%M:%S")
    
    # Build the response JSON
    answer = {
        "response": response,
        "history": history,
        "status": 200,
        "time": time
    }
    
    # Build the log information
    log = "[" + time + "] " + '", prompt:"' + prompt + '", response:"' + repr(response) + '"'
    print(log)
    return answer

# Main function entry
if __name__ == '__main__':
    # Load the pretrained tokenizer and model - PyTorch 2.0 optimized version
    tokenizer = AutoTokenizer.from_pretrained(
        "/root/autodl-tmp/ZhipuAI/chatglm3-6b", 
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        "/root/autodl-tmp/ZhipuAI/chatglm3-6b", 
        trust_remote_code=True,
        torch_dtype=torch.float16,  # PyTorch 2.0 supports float16 better
        device_map="auto"  # Use the automatic device mapping of PyTorch 2.0
    )
    
    model.eval()  # Set the model to evaluation mode
    
    # Start the FastAPI application
    uvicorn.run(app, host='0.0.0.0', port=6006, workers=1)
```

Run the code above in the uv environment. Open a new terminal to test the reply:
```shell
curl -X POST http://localhost:6006 -H "Content-Type: application/json" -d '{
  "prompt": "你好",
  "history": [],
  "max_length": 2048,
  "top_p": 0.7,
  "temperature": 0.95
}'
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-5.webp" alt="Screenshot of the curl request to the FastAPI service" width="90%">
    <p>5.jpg</p>
</div>



The service returns the status below:

<div align='center'>
    <img src="/images/chatglm/extra-images/image-6.webp" alt="Screenshot of the FastAPI service response" width="90%">
    <p>6.jpg</p>
</div>

## Official Chat Interface

After learning the basic Transformer model call and the FastAPI service deployment, we can go further and try the interactive Chat interface that the official project provides. In the official ChatGLM3 examples, there are two mainstream lightweight web interaction options:
- web_demo_gradio.py (based on Gradio)
- web_demo_streamlit.py (based on Streamlit)

Both frameworks support fast construction of a model front end. They fit local debugging and demonstration. In this example we use Streamlit, because its layout is flexible and fits a feature-rich interactive interface. When we build an application, we can refer to the code the official site provides to find best practices.

Because we need to access the service from outside on the AutoDL platform, we can map the service through port 6006 to reach the web interface remotely.

1. clone the project and change the model path to the local one

```shell
git clone https://github.com/THUDM/ChatGLM3.git

cd ChatGLM3/basic_demo

vim web_demo_streamlit.py 
```
Change MODEL_PATH and TOKENIZER_PATH to: '/root/autodl-tmp/ZhipuAI/chatglm3-6b'

<div align='center'>
    <img src="/images/chatglm/extra-images/image-7.webp" alt="Screenshot of editing the model path in web_demo_streamlit.py" width="90%">
    <p>7.jpg</p>
</div>


Run and start the streamlit application:
```shell
streamlit run web_demo_streamlit.py --server.address 127.0.0.1 --server.port 6006
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-8.webp" alt="Screenshot of the running streamlit chat application" width="90%">
    <p>8.jpg</p>
</div>


In AutoDL, you need to map the interface to the local machine through the custom service of the instance. See the steps below:

<div align='center'>
    <img src="/images/chatglm/extra-images/image-9.webp" alt="Screenshot of mapping the AutoDL custom service port" width="90%">
    <p>9.jpg</p>
</div>


Access the demo locally through http://localhost:6006. The result is below:

<div align='center'>
    <img src="/images/chatglm/extra-images/image-10.webp" alt="Screenshot of the chat demo in the local browser" width="90%">
    <p>10.jpg</p>
</div>

## Connect to LangChain to Build a Knowledge Base and Deploy an RAG Application

With the FastAPI deployment or the Streamlit web interface above, ChatGLM3-6B can only answer based on its pretrained knowledge. But what if I want it to answer questions about our company internal documents, the latest technical material, or a specific domain knowledge?

That needs **RAG (Retrieval-Augmented Generation)**. In short, it means "retrieval-augmented generation": first retrieve related information from a knowledge base, then let the model generate an answer based on that information. Next, this subsection builds a complete knowledge base assistant. It builds the corpus with Sentence Transformer and the Chroma vector database, and connects ChatGLM3-6B to the LangChain framework to implement a complete RAG flow.


1. Download the corpus content

Go to the data storage directory and download the knowledge base source:
```shell
cd /root/autodl-tmp
# Download all knowledge base sources
git clone https://github.com/datawhalechina/self-llm.git
git clone https://github.com/datawhalechina/llm-universe.git
git clone https://github.com/datawhalechina/prompt-engineering-for-developers.git
git clone https://github.com/datawhalechina/so-large-lm.git
git clone https://github.com/datawhalechina/hugging-llm.git
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-11.webp" alt="Screenshot of cloning the knowledge base repositories" width="90%">
    <p>11.jpg</p>
</div>

2. Environment verification test
```python
# Full ChatGLM3-6B LangChain integration test
import sys
print(f"Python版本: {sys.version}")

try:
    # Core dependency test
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import cached_download
    from langchain.embeddings.huggingface import HuggingFaceEmbeddings
    from langchain.vectorstores import Chroma
    from langchain.chains import RetrievalQA
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    
    print("✅ 所有核心组件导入成功！")
    
    # Test the actual function
    embeddings = HuggingFaceEmbeddings(
        model_name="/root/autodl-tmp/sentence-transformer"
    )
    print("✅ 向量化模型加载成功！")
    
    print("🎉 ChatGLM3-6B LangChain环境配置完成！")
    
except Exception as e:
    print(f"❌ 错误详情: {e}")
    import traceback
    traceback.print_exc()
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-12.webp" alt="Screenshot of the environment verification test result" width="90%">
    <p>12.jpg</p>
</div>

3. Download the Sentence-Transformer model to vectorize the database
```python
# Create the vector model directory
mkdir -p /root/autodl-tmp/sentence-transformer
cd /root/autodl-tmp

# Download the multilingual vector model
modelscope download --model=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --local_dir=./sentence-transformer
```

4. Create the vector database

```python
# dbinit.py
# First import the required third-party libraries
from langchain.document_loaders import UnstructuredFileLoader
from langchain.document_loaders import UnstructuredMarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from tqdm import tqdm
import os
import chardet

# Function to get file paths
def get_files(dir_path):
    file_list = []
    for filepath, dirnames, filenames in os.walk(dir_path):
        for filename in filenames:
            if filename.endswith(".md") or filename.endswith(".txt"):
                file_list.append(os.path.join(filepath, filename))
    return file_list

# Detect the file encoding
def detect_encoding(file_path):
    with open(file_path, 'rb') as f:
        raw_data = f.read(10000)  # Read the first 10KB for detection
        result = chardet.detect(raw_data)
        return result['encoding']

# Safely read the file content
def safe_read_file(file_path):
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1', 'cp1252']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read()
                return content, encoding
        except UnicodeDecodeError:
            continue
        except Exception as e:
            print(f"读取文件 {file_path} 时出错: {e}")
            continue
    
    # If all encodings fail, try automatic detection
    try:
        detected_encoding = detect_encoding(file_path)
        if detected_encoding:
            with open(file_path, 'r', encoding=detected_encoding) as f:
                content = f.read()
                return content, detected_encoding
    except:
        pass
    
    return None, None

# Improved file loading function
def get_text_robust(dir_path):
    file_lst = get_files(dir_path)
    docs = []
    failed_files = []
    
    print(f"\n开始处理文件夹: {dir_path}")
    print(f"找到 {len(file_lst)} 个文件")
    
    for one_file in tqdm(file_lst, desc=f"处理 {os.path.basename(dir_path)}"):
        try:
            file_type = one_file.split('.')[-1]
            
            # First try the original loader
            try:
                if file_type == 'md':
                    loader = UnstructuredMarkdownLoader(one_file)
                elif file_type == 'txt':
                    loader = UnstructuredFileLoader(one_file)
                else:
                    continue
                docs.extend(loader.load())
                
            except UnicodeDecodeError:
                # On an encoding error, use the safe read method
                print(f"\n编码错误，尝试安全读取: {one_file}")
                content, encoding = safe_read_file(one_file)
                if content:
                    docs.append(Document(
                        page_content=content, 
                        metadata={"source": one_file, "encoding": encoding}
                    ))
                    print(f"成功读取，使用编码: {encoding}")
                else:
                    failed_files.append(one_file)
                    print(f"跳过文件: {one_file}")
                    
        except Exception as e:
            failed_files.append(one_file)
            print(f"\n处理文件失败: {one_file}, 错误: {e}")
            continue
    
    print(f"\n文件夹 {dir_path} 处理完成:")
    print(f"- 成功处理: {len(file_lst) - len(failed_files)} 个文件")
    print(f"- 失败文件: {len(failed_files)} 个")
    if failed_files:
        print("失败文件列表:")
        for f in failed_files[:5]:  # Only show the first 5
            print(f"  - {f}")
        if len(failed_files) > 5:
            print(f"  - ... 还有 {len(failed_files) - 5} 个文件")
    
    return docs

# Target folders
tar_dir = [
    "/root/autodl-tmp/self-llm",
    "/root/autodl-tmp/llm-universe",
    "/root/autodl-tmp/prompt-engineering-for-developers",
    "/root/autodl-tmp/so-large-lm",
    "/root/autodl-tmp/hugging-llm",
]

# Load the target files
docs = []
for i, dir_path in enumerate(tar_dir):
    print(f"\n=== 处理第 {i+1}/{len(tar_dir)} 个文件夹 ===")
    try:
        folder_docs = get_text_robust(dir_path)
        docs.extend(folder_docs)
        print(f"累计文档数量: {len(docs)}")
    except Exception as e:
        print(f"处理文件夹 {dir_path} 时出错: {e}")
        continue

print(f"\n=== 文档加载完成 ===")
print(f"总文档数量: {len(docs)}")

# Split the text into chunks
print("\n开始文本分块...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=150)
split_docs = text_splitter.split_documents(docs)
print(f"分块后文档数量: {len(split_docs)}")

# Load the open source word embedding model
print("\n加载词向量模型...")
embeddings = HuggingFaceEmbeddings(model_name="/root/autodl-tmp/sentence-transformer")

# Build the vector database
print("\n构建向量数据库...")
persist_directory = 'data_base/vector_db/chroma'
vectordb = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory=persist_directory
)

# Persist
vectordb.persist()
print("\n=== 向量数据库构建完成！ ===")
print(f"数据库位置: {persist_directory}")
print(f"处理的文档数量: {len(docs)}")
print(f"向量化的文本块数量: {len(split_docs)}")
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-13.webp" alt="Screenshot of the vector database build output" width="90%">
    <p>13.jpg</p>
</div>


In the end it loaded 450 documents and 25768 text chunks. Each document was split into about 57 text chunks on average. The `chunk_size=500, chunk_overlap=150` setting fits text chunk retrieval. It is not too large or too small.

`Failed to send telemetry event` is only a version compatibility warning from ChromaDB when it tries to send usage statistics. The important point is that the vector database itself works normally.

<div align='center'>
    <img src="/images/chatglm/extra-images/image-14.webp" alt="Screenshot of the ChromaDB telemetry warning message" width="90%">
    <p>14.jpg</p>
</div>


5. Connect ChatGLM to LangChain

LangChain is a framework. It requires all LLMs to follow a unified interface standard, so a model (here ChatGLM) can become a standard component and take part in advanced flows such as prompt engineering, memory management, retrieval augmentation, and intelligent agents.

First we implement the LangChain wrapper of ChatGLM through a unified LLM class:

```python
# LLM.py
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class ChatGLM_LLM(LLM):
    # Custom LLM class based on the local ChatGLM
    tokenizer : AutoTokenizer = None
    model: AutoModelForCausalLM = None

    def __init__(self, model_path :str):
        # model_path: the ChatGLM model path
        # Initialize the model from the local path
        super().__init__()
        print("正在从本地加载模型...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True).to(torch.bfloat16).cuda()
        self.model = self.model.eval()
        print("完成本地模型的加载")

    def _call(self, prompt : str, stop: Optional[List[str]] = None,
                run_manager: Optional[CallbackManagerForLLMRun] = None,
                **kwargs: Any):
        # Override the calling function
        response, history = self.model.chat(self.tokenizer, prompt , history=[])
        return response
        
    @property
    def _llm_type(self) -> str:
        return "ChatGLM3-6B"
```

Check whether ChatGLM got the vector knowledge base augmentation. Put it in the same directory as LLM.py:

```python
# test_qa_chain.py
from langchain.vectorstores import Chroma
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from LLM import ChatGLM_LLM
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
import os

def load_chain():
    """Load the retrieval QA chain"""
    print("正在加载向量数据库...")
    
    # Define Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="/root/autodl-tmp/sentence-transformer")

    # Vector database persistence path
    persist_directory = 'data_base/vector_db/chroma'

    # Load the database
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    print("正在加载ChatGLM模型...")
    # Load the custom LLM
    llm = ChatGLM_LLM(model_path="/root/autodl-tmp/ZhipuAI/chatglm3-6b")

    # Define a Prompt Template
    template = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答案。尽量使答案简明扼要。总是在回答的最后说"谢谢你的提问！"。
{context}
问题: {question}
有用的回答:"""

    QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context","question"],template=template)

    # Build the retrieval QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm,
        retriever=vectordb.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt":QA_CHAIN_PROMPT}
    )
    
    return qa_chain

def test_qa_chain():
    """Test the retrieval QA chain result"""
    # Load the QA chain
    qa_chain = load_chain()
    
    # Test questions
    questions = [
        "什么是 Self LLM？",
        "ChatGLM3-6B 有什么特点？",
        "如何部署 ChatGLM 模型？"
    ]
    
    print("\n=== 开始测试检索问答链 ===")
    
    for i, question in enumerate(questions, 1):
        print(f"\n--- 测试问题 {i} ---")
        print(f"问题：{question}")
        
        # Retrieval QA chain answer
        result = qa_chain({"query": question})
        print(f"检索问答链回答：{result['result']}")
        
        # Show the number of related documents retrieved
        print(f"检索到相关文档数量：{len(result['source_documents'])}")
        print("-" * 50)

if __name__ == "__main__":
    test_qa_chain()
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-15.webp" alt="Screenshot of the retrieval QA chain test output" width="90%">
    <p>15.jpg</p>
</div>


## LoRA Fine-Tuning Deployment

Fine-tuning is a very important skill. For example, Tencent Animation has a comic character AI assistant that lets users talk directly with a comic character. If we use the original ChatGLM3-6B model, the model still only remembers that it is ChatGLM3-6B, not that it is the setting of some character.

We need to train only a small set of new parameters and update the model setting. We can use LoRA (Low-Rank Adaptation) to build a personalized style LLM.


1. Download the training dataset

Format: instruction-input-output triple structure (see the Self-Instruct paper)
```shell
wget https://raw.githubusercontent.com/datawhalechina/self-llm/master/dataset/huanhuan.json
```

2. Train the LoRA weights
```python
# lora_finetune.py
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer
import pandas as pd
from peft import TaskType, get_peft_model, LoraConfig
import json
import os

# Data processing function
def process_func(example):
    MAX_LENGTH = 512
    input_ids, labels = [], []
    
    instruction_text = "\n".join([
        "<|system|>",
        "现在你要扮演皇帝身边的女人--甄嬛",
        "<|user|>",
        example["instruction"] + example["input"] + "<|assistant|>"
    ]).strip() + "\n"
    
    instruction = tokenizer(
        instruction_text,
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors=None
    )["input_ids"]
    
    response = tokenizer(
        example["output"],
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors=None
    )["input_ids"]
    
    input_ids = instruction + response + [tokenizer.eos_token_id]
    labels = [tokenizer.pad_token_id] * len(instruction) + response + [tokenizer.eos_token_id]
    
    # Make sure the lengths match
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    else:
        pad_len = MAX_LENGTH - len(input_ids)
        input_ids += [tokenizer.pad_token_id] * pad_len
        labels += [tokenizer.pad_token_id] * pad_len
    
    labels = [(l if l != tokenizer.pad_token_id else -100) for l in labels]

    return {
        "input_ids": input_ids,
        "labels": labels
    }

# 🔥 Change the training parameter config - update the save path
args = TrainingArguments(
    output_dir="/root/output/ChatGLM-Lora",  # 🔥 Change to the given path
     per_device_train_batch_size=1,  # Increase the batch size
    gradient_accumulation_steps=8,
    logging_steps=10,
    num_train_epochs=3,  # Increase to 3 epochs
    learning_rate=2e-4,  # Slightly increase the learning rate
    save_steps=100,
    save_total_limit=2,
    dataloader_pin_memory=False,
    remove_unused_columns=False
)

if __name__ == "__main__":
    print("🚀 开始ChatGLM3-6B Lora微调...")
    
    # 1. Load the dataset
    print("📊 加载数据集...")
    df = pd.read_json('./huanhuan.json')
    ds = Dataset.from_pandas(df)
    print(f"数据集大小: {len(ds)}")
    
    # 2. Load the tokenizer
    print("🔤 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "/root/autodl-tmp/ZhipuAI/chatglm3-6b",
        trust_remote_code=True
    )
    
    # 3. Data preprocessing
    print("⚙️ 数据预处理...")
    tokenized_ds = ds.map(process_func, remove_columns=ds.column_names)
    
    # 4. Load the model
    print("🤖 加载ChatGLM3-6B模型...")
    model = AutoModelForCausalLM.from_pretrained(
        "/root/autodl-tmp/ZhipuAI/chatglm3-6b",
        torch_dtype=torch.half,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    # 5. Create the LoRA parameters
    print("🔧 配置LoRA参数...")
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, 
        target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],  # More modules
        r=16,
        lora_alpha=32,
        lora_dropout=0.1
    )
    
    # 6. Merge the model
    print("🔗 应用LoRA适配器...")
    model = get_peft_model(model, config)
    
    # Make sure the LoRA parameters are trainable
    model.train()
    for name, param in model.named_parameters():
        if 'lora' in name.lower():
            param.requires_grad = True
            print(f"✅ 激活LoRA参数: {name}")
    
    # Print the trainable parameter statistics
    model.print_trainable_parameters()
    
    # 7. Configure the data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=None,
        padding=True,
        return_tensors="pt"
    )
    
    # 8. Create the trainer
    print("🏃 创建训练器...")
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )
    
    # 9. Start training
    print("🎯 开始训练...")
    trainer.train()
    
    # 10. Save the model - 🔥 enhanced save logic
    print("💾 保存LoRA权重...")
    
    # Make sure the directory exists
    save_path = "/root/output/ChatGLM-Lora"
    os.makedirs(save_path, exist_ok=True)
    
    # Save the LoRA weights
    trainer.save_model(save_path)
    
    # Use model.save_pretrained directly to make sure the save succeeds
    model.save_pretrained(save_path)
    
    # Check whether the save succeeded
    required_files = ["adapter_config.json", "adapter_model.bin"]
    all_files_exist = all(os.path.exists(os.path.join(save_path, f)) for f in required_files)
    
    if all_files_exist:
        print(f"✅ LoRA权重已成功保存到: {save_path}")
        print(f"📁 保存的文件:")
        for file in os.listdir(save_path):
            file_path = os.path.join(save_path, file)
            file_size = os.path.getsize(file_path)
            print(f"   - {file} ({file_size} bytes)")
    else:
        print("❌ 保存失败！缺少必要文件:")
        for f in required_files:
            if not os.path.exists(os.path.join(save_path, f)):
                print(f"   ❌ 缺少: {f}")
    
    print("✅ 微调完成！")
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-16.webp" alt="Screenshot of the LoRA training output" width="90%">
    <p>16.jpg</p>
</div>

3. Load the LoRA weights to test the result:

```python
# lora_models.py
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# Load the base model and tokenizer
model = AutoModelForCausalLM.from_pretrained("/root/autodl-tmp/ZhipuAI/chatglm3-6b", 
                                           trust_remote_code=True, 
                                           low_cpu_mem_usage=True,
                                           torch_dtype=torch.half,
                                           device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("/root/autodl-tmp/ZhipuAI/chatglm3-6b", 
                                         use_fast=False, 
                                         trust_remote_code=True)

# Load the LoRA weights
p_model = PeftModel.from_pretrained(model, model_id="/root/output/ChatGLM-Lora")

# Test function
def test_model(question):
    # Build the input in the same format as training
    prompt = "<|system|>\n现在你要扮演皇帝身边的女人--甄嬛\n<|user|>\n{}\n<|assistant|>\n".format(question)
    
    inputs = tokenizer(prompt, return_tensors="pt").to(p_model.device)
    
    with torch.no_grad():
        outputs = p_model.generate(
            **inputs,
            max_length=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response

# Test questions
test_questions = [
    "你是谁？",
    "你的父亲是谁？",
    "你觉得皇上怎么样？",
    "你最喜欢什么？"
]

print("=== LoRA微调后的甄嬛模型测试 ===")
for question in test_questions:
    print(f"\n问题: {question}")
    answer = test_model(question)
    print(f"甄嬛: {answer.split('<|assistant|>')[-1].strip()}")
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-17.webp" alt="Screenshot of the Zhenhuan model test after LoRA fine-tuning" width="90%">
    <p>17.jpg</p>
</div>


Note: limited by the data disk size, and because the prompt also affects the result, a better result can come from more training rounds in your own training.

## Code Interpreter Deployment and Use

Imagine this: ChatGLM can not only write code for you, but also run that code and give you the result. What kind of experience would that bring?

When you use the ChatGLM normal mode and ask "help me compute the sum from 1 to 100", the model returns the code `sum(range(1,101))`. When you use the Code Interpreter mode and ask the same question, the model not only returns the code, but also runs the code, and finally tells you the result directly: 5050.

With the Interpreter, you can complete automatic program debugging and correction, instead of retrying through repeated input.

Below we use the official demo. In the steps above we already cloned the ChatGLM3 repository code, so here we go into it directly:

```shell
cd /root/autodl-tmp/ChatGLM3/composite_demo
```

Set the environment variables:
```shell
export MODEL_PATH=/root/autodl-tmp/ZhipuAI/chatglm3-6b
export IPYKERNEL=python3
```

Still use streamlit to start the service on 6006:
```shell
streamlit run main.py --server.port 6006
```

<div align='center'>
    <img src="/images/chatglm/extra-images/image-18.webp" alt="Screenshot of starting the Code Interpreter streamlit service" width="90%">
    <p>18.jpg</p>
</div>

The running interface is:

<div align='center'>
    <img src="/images/chatglm/extra-images/image-19.webp" alt="Screenshot of the Code Interpreter running interface" width="90%">
    <p>19.jpg</p>
</div>

Switch to Code Interpreter mode and ask a question. It can run the code and generate the result:

<div align='center'>
    <img src="/images/chatglm/extra-images/image-20.webp" alt="Screenshot of the Code Interpreter generating a code result" width="90%">
    <p>20.jpg</p>
</div>
