---
title: "Phi-4 WebDemo Deployment"
description: "Install the dependencies, prepare the Streamlit chatbot script, and run the Phi-4 WebDemo on port 6006."
---

## Environment Setup

The base environment for this page is:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This page assumes that you have already installed the PyTorch (cuda) environment above. Install it yourself if you have not.

Change the pip source to speed up the download, then install the dependency packages.

```bash
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install transformers==4.44.2
pip install huggingface-hub==0.25.0
pip install accelerate==0.34.2
pip install modelscope==1.18.0
pip install streamlit==1.41.1
```

> Some learners may have trouble with the environment setup. We prepared a Phi-4 environment image on the AutoDL platform. Click the link below and create an AutoDL instance directly. ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-phi4***

## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name (how do you find this name? Search the model in the ModelScope community, as shown in the boxed area in the figure), the `cache_dir` argument is the model download path, and the `revision` argument defaults to `master`.

Create a file named `model_download.py` in `/root/autodl-tmp` and enter the content below. Save the file after you paste the code. Run `python model_download.py` to start the download. The model size is about 28 GB, and the download takes about 10 to 20 minutes.


## Code Preparation

Create a file named `chatBot.py` under the `/root/autodl-tmp` path and enter the content below. Save the file after you paste the code. The code below has detailed comments. If anything is unclear, feel free to open an issue.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import streamlit as st

# Create a title and a link in the sidebar
with st.sidebar:
    st.markdown("## Phi4 LLM")
    "[开源大模型食用指南 self-llm](https://github.com/datawhalechina/self-llm.git)"
    # Create a slider to select the maximum length, range 0 to 8192, default 512 (Qwen2.5 supports 128K context and can generate up to 8K tokens)
    max_length = st.slider("max_length", 0, 8192, 512, step=1)

# Create a title and a subtitle
st.title("💬 Phi4 Chatbot")
st.caption("🚀 A streamlit chatbot powered by Self-LLM")

# Define the model path
mode_name_or_path = '/root/autodl-tmp/LLM-Research/phi-4'

# Define a function to get the model and the tokenizer
@st.cache_resource
def get_model():
    # Get the tokenizer from the pre-trained model
    tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id = 100265
    # Get the model from the pre-trained model and set the model parameters
    model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16,  device_map="auto")

    return tokenizer, model

# Load the Qwen2.5 model and tokenizer
tokenizer, model = get_model()

# If session_state has no "messages", create a list with a default message
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "有什么可以帮您的？"}]

# Loop over all messages in session_state and show them in the chat interface
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# If the user enters content in the chat input box, do the following
if prompt := st.chat_input():

    # Show the user input in the chat interface
    st.chat_message("user").write(prompt)

    # Add the user input to the messages list in session_state
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Pass the conversation to the model and get the reply
    input_ids = tokenizer.apply_chat_template(st.session_state.messages,tokenize=False,add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to(model.device)
    generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=max_length)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # Add the model output to the messages list in session_state
    st.session_state.messages.append({"role": "assistant", "content": response})
    # Show the model output in the chat interface
    st.chat_message("assistant").write(response)
    # print(st.session_state) # Print session_state for debugging
```

## Run the Demo

Run the following command in the terminal to start the streamlit service. Follow the `autodl` instructions to map the port to your local machine. Then open the link http://localhost:6006/ in your browser to see the chat interface.

```bash
streamlit run /root/autodl-tmp/chatBot.py --server.address 127.0.0.1 --server.port 6006
```

![Phi-4 WebDemo chat interface](/images/phi4/image03-1.webp)
