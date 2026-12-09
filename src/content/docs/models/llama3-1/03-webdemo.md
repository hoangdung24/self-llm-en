---
title: "Llama 3.1 8B Instruct WebDemo Deployment"
description: "Build a Streamlit chat WebDemo for Llama 3.1 8B Instruct and open it in a browser."
---

## Environment Preparation


```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```
> This article assumes that the learner has installed the Pytorch (cuda) environment above. If not, install it first.

Change the pip source to speed up downloads, then install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.16.1
pip install langchain==0.2.3
pip install streamlit==1.37.0
pip install transformers==4.43.2
pip install accelerate==0.32.1
```

> Some learners may hit problems when configuring the environment. We prepared a LLaMA3-1 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-llama3.1***


## Model Download

Use the snapshot_download function from modelscope to download the model. The first argument is the model name. The cache_dir argument is the model download path.

Create a file named `model_download.py` and put the content below in it. Save the file after pasting, as shown in the image. Run `python model_download.py` to start the download. The model size is 16 GB. The download takes about 12 minutes.

```python  
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('LLM-Research/Meta-Llama-3.1-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your own model download path.

## Code Preparation

Create a file named `chatBot.py` and put the content below in it. Save the file after pasting. The code below has detailed comments. If you do not understand something, open an issue.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import streamlit as st

# Create a title and a link in the sidebar
with st.sidebar:
    st.markdown("## LLaMA3.1 LLM")
    "[开源大模型食用指南 self-llm](https://github.com/datawhalechina/self-llm.git)"

# Create a title and a subtitle
st.title("💬 LLaMA3.1 Chatbot")
st.caption("🚀 A streamlit chatbot powered by Self-LLM")

# Define the model path
mode_name_or_path = '/root/autodl-tmp/LLM-Research/Meta-Llama-3___1-8B-Instruct'

# Define a function to get the model and tokenizer
@st.cache_resource
def get_model():
    # Get the tokenizer from the pretrained model
    tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    # Get the model from the pretrained model and set the model parameters
    model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16).cuda()
  
    return tokenizer, model

# Load the LLaMA3 model and tokenizer
tokenizer, model = get_model()

# If there is no "messages" in session_state, create a list with a default message
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Loop over all messages in session_state and show them in the chat interface
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# If the user types content in the chat input box, run the code below
if prompt := st.chat_input():
    
    # Show the user input in the chat interface
    st.chat_message("user").write(prompt)
    
    # Append the user input to the messages list in session_state
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Send the conversation to the model and get the reply
    input_ids = tokenizer.apply_chat_template(st.session_state["messages"],tokenize=False,add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
    generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=512)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # Append the model output to the messages list in session_state
    st.session_state.messages.append({"role": "assistant", "content": response})
    # Show the model output in the chat interface
    st.chat_message("assistant").write(response)
    print(st.session_state)
```

## Run the Demo

Run the command below in the terminal to start the streamlit service. `server.port` can change the port.
```bash
streamlit run chatBot.py --server.address 127.0.0.1 --server.port 6006
```

Click the custom service.

![Custom service option in the AutoDL panel](/images/llama3-1/03-3.webp)

![Port mapping settings in the AutoDL panel](/images/llama3-1/03-4.webp)

Open an `ssh` connection in the local terminal and enter the password.

![SSH connection command and password prompt](/images/llama3-1/03-5.webp)

Open the link http://localhost:6006/ in your local browser. You can then see the deployed `WebDemo` chat interface. The running result looks like this:

![Streamlit chat WebDemo running in the browser](/images/llama3-1/03-2.webp)
