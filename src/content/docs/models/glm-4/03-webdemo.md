---
title: "GLM-4-9B-chat WebDemo Deployment"
description: "Build a Streamlit chat demo for GLM-4-9B-chat and run it on a remapped port."
---

## Environment Setup
On the autodl platform, rent a machine with a 4090 or similar GPU that has 24 GB of video memory. Select the image PyTorch-->2.1.0-->3.10(ubuntu22.04)-->12.1 as shown below.
Next, open the JupyterLab of the server you just rented. Open a terminal inside it to configure the environment, download the model, and run the demo.
![Screenshot of the machine configuration options](/images/glm-4/image03-1.webp)
Change the pip source and install the dependencies.
```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.9.5
pip install "transformers>=4.37.0"
pip install streamlit==1.24.0
pip install sentencepiece==0.1.99
pip install accelerate==0.24.1
pip install transformers_stream_generator==0.0.4
pip install tiktoken
```
> Some users may hit problems while configuring the environment. We prepared a GLM-4 environment image on the AutoDL platform. This image fits the GLM-4 deployment environment that this tutorial needs. Click the link below to create an AutoDL example directly. vLLM requires a high torch version. A higher version supports more models and gives better results, so we build a fresh image. **https://www.codewithgpu.com/i/datawhalechina/self-llm/GLM-4**


## Model Download
Use the snapshot_download function from modelscope to download the model. The first parameter is the model name. The cache_dir parameter is the download path for the model.

Create a download.py file under /root/autodl-tmp and put the content below in it. Save the file after you paste the code, as shown below. Then run python /root/autodl-tmp/download.py to start the download. The download takes about 2 minutes.

```python
mport torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('ZhipuAI/glm-4-9b-chat', cache_dir='/root/autodl-tmp', revision='master')
```

## Code Preparation

Create a `ChatBot.py` file under `/root/autodl-tmp` and put the content below in it. Save the file after you paste the code. The code below has detailed comments. If something is not clear, open an issue.

```python
# Import the required libraries
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
import torch
import streamlit as st

# Create a title and a link in the sidebar
with st.sidebar:
    st.markdown("## ChatGLM4")
    "[开源大模型食用指南 self-llm](https://github.com/datawhalechina/self-llm.git)"
    # Create a slider to choose the max length, range 0 to 1024, default 512
    max_length = st.slider("max_length", 0, 1024, 512, step=1)

# Create a title and a subtitle
st.title("💬 ChatGLM4 Chatbot")
st.caption("🚀 A streamlit chatbot powered by Self-LLM")

# Define the model path
mode_name_or_path = 'autodl-tmp/ZhipuAI/glm-4-9b-chat'

# Define a function that gets the model and tokenizer
@st.cache_resource
def get_model():
    # Get the tokenizer from the pretrained model
    tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, use_fast=False, trust_remote_code=True)
    # Get the model from the pretrained model and set the model parameters
    model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16,  device_map="auto", trust_remote_code=True)
  
    return tokenizer, model

# Load the model and tokenizer of Qwen1.5-4B-Chat
tokenizer, model = get_model()

# If "messages" is not in session_state, create a list with a default message
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "有什么可以帮您的？"}]

# Loop over all messages in session_state and show them in the chat view
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# If the user enters content in the chat input box, do the following
if prompt := st.chat_input():
    # Add the user input to the messages list in session_state
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Show the user input in the chat view
    st.chat_message("user").write(prompt)
    
    # Build the input     
    input_ids = tokenizer.apply_chat_template(st.session_state.messages,tokenize=False,add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
    generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    # Add the model output to the messages list in session_state
    st.session_state.messages.append({"role": "assistant", "content": response})
    # Show the model output in the chat view
    st.chat_message("assistant").write(response)
    # print(st.session_state)
```


## Run the Demo

Run the command below in the terminal to start the streamlit service. Follow the `autodl` instructions to map the port to your local machine. Then open the link http://localhost:6006/ in a browser to see the chat view.

```bash
streamlit run /root/autodl-tmp/ChatBot.py --server.address 127.0.0.1 --server.port 6006
```

As shown below:

![The GLM-4 chat demo running in the browser](/images/glm-4/image03-2.webp)
