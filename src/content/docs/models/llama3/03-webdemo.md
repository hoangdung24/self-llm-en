---
title: "LLaMA3 8B Instruct WebDemo Deployment"
description: "Build a Streamlit chat demo for LLaMA3-8B-Instruct and serve it on port 6006."
---

## Environment preparation

Rent a GPU machine with 24G of VRAM, such as a 3090, on the autodl platform. Select the image `PyTorch-->2.1.0-->3.10(ubuntu20.04)-->12.1 ` as shown below.

![Screenshot of the machine configuration options](/images/llama3/image-1.webp)
Next, open the JupyterLab of the server you just rented, and open a terminal in it to start environment setup, model download, and the run demo.

Switch the pip source to speed up the download and install the dependency packages.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Change the pypi source to speed up library installation
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.11.0
pip install langchain==0.1.15
pip install "transformers>=4.40.0" accelerate tiktoken einops scipy transformers_stream_generator==0.1.16
pip install streamlit
```

> Some students may hit problems while configuring the environment. For that reason we prepared a LLaMA3 environment image on the AutoDL platform. This image works for all deployment environments in this repository. Click the link below and create an Autodl example directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-LLaMA3***

## Model download

Use the snapshot_download function from modelscope to download the model. The first parameter is the model name, and the parameter cache_dir is the model download path.

Create a new file named model_download.py under the path /root/autodl-tmp and enter the following content in it. Remember to save the file after you paste the code, as shown below. Run `python /root/autodl-tmp/model_download.py` to start the download. The model size is 15 GB, and the download takes about 2 minutes.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os

model_dir = snapshot_download('LLM-Research/Meta-Llama-3-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

## Code preparation

Create a new file named `chatBot.py` under the path `/root/autodl-tmp` and enter the following content in it. Remember to save the file after you paste the code. The code below has very detailed comments. If you do not understand something, you are welcome to raise an issue.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import streamlit as st

# Create a title and a link in the sidebar
with st.sidebar:
    st.markdown("## LLaMA3 LLM")
    "[开源大模型食用指南 self-llm](https://github.com/datawhalechina/self-llm.git)"

# Create a title and a subtitle
st.title("💬 LLaMA3 Chatbot")
st.caption("🚀 A streamlit chatbot powered by Self-LLM")

# Define the model path
mode_name_or_path = '/root/autodl-tmp/LLM-Research/Meta-Llama-3-8B-Instruct'

# Define a function that gets the model and tokenizer
@st.cache_resource
def get_model():
    # Get the tokenizer from the pretrained model
    tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    # Get the model from the pretrained model and set the model parameters
    model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16).cuda()
  
    return tokenizer, model

def bulid_input(prompt, history=[]):
    system_format='<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>'
    user_format='<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>'
    assistant_format='<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>\n'
    history.append({'role':'user','content':prompt})
    prompt_str = ''
    # Concatenate the history conversation
    for item in history:
        if item['role']=='user':
            prompt_str+=user_format.format(content=item['content'])
        else:
            prompt_str+=assistant_format.format(content=item['content'])
    return prompt_str + '<|start_header_id|>assistant<|end_header_id|>\n\n'

# Load the model and tokenizer of LLaMA3
tokenizer, model = get_model()

# If there is no "messages" in session_state, create a list that holds the default messages
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Loop over all messages in session_state and show them in the chat interface
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# If the user enters content in the chat input box, run the following operations
if prompt := st.chat_input():
    
    # Show the user input in the chat interface
    st.chat_message("user").write(prompt)
    
    # Build the input
    input_str = bulid_input(prompt=prompt, history=st.session_state["messages"])
    input_ids = tokenizer.encode(input_str, add_special_tokens=False, return_tensors='pt').cuda()
    outputs = model.generate(
        input_ids=input_ids, max_new_tokens=512, do_sample=True,
        top_p=0.9, temperature=0.5, repetition_penalty=1.1, eos_token_id=tokenizer.encode('<|eot_id|>')[0]
        )
    outputs = outputs.tolist()[0][len(input_ids[0]):]
    response = tokenizer.decode(outputs)
    response = response.strip().replace('<|eot_id|>', "").replace('<|start_header_id|>assistant<|end_header_id|>\n\n', '').strip()

    # Add the model output to the messages list in session_state
    # st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": response})
    # Show the model output in the chat interface
    st.chat_message("assistant").write(response)
    print(st.session_state)
```

## Run the demo

Run the following command in the terminal to start the streamlit service. Follow the `autodl` instructions to map the port to your local machine. Then open the link http://localhost:6006/ in your browser to see the chat interface.

```bash
streamlit run /root/autodl-tmp/chatBot.py --server.address 127.0.0.1 --server.port 6006
```

As shown below, you can see that LLaMA3 has a built-in chain of thought. The training dataset probably already held cot-style data. LLaMA3 is strong!

![Screenshot of the LLaMA3 chatbot answering a question](/images/llama3/image-3.webp)
