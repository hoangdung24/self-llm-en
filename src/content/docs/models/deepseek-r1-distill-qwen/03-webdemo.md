---
title: "DeepSeek-R1-Distill-Qwen-7B WebDemo Deployment"
description: "Build a Streamlit chat WebDemo for DeepSeek-R1-Distill-Qwen-7B and run it on a local port."
---

## Environment preparation

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This article assumes that you have already installed the Pytorch (cuda) environment above. If not, install it yourself.

Switch the pip source to speed up downloads and install the dependencies.

```shell
# Upgrade pip
python -m pip install --upgrade pip
# Switch the pypi source to speed up library installs
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install transformers==4.48.2
pip install accelerate==1.3.0
pip install modelscope==1.22.3
pip install streamlit==1.41.1
```

> Some learners may hit problems when they set up the environment. On the AutoDL platform we prepared an environment image for DeepSeek-R1-Distill-Qwen. Click the link below and create an Autodl instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/DeepSeek-R1-Distill-Qwen***

## Download the model

Use the `snapshot_download` function from modelscope to download the model. The first argument is the model name. The `cache_dir` argument is the download path for the model.

Create a `model_download.py` file and put the content below in it. Save the file after you paste the code. Then run `python model_download.py` to start the download.

```python
from modelscope import snapshot_download

model_dir = snapshot_download('deepseek-ai/DeepSeek-R1-Distill-Qwen-7B', cache_dir='/root/autodl-tmp', revision='master')
```

> Note: remember to change `cache_dir` to your model download path.

## Prepare the code

Create a `chatBot.py` file and put the content below in it. Save the file after you paste the code. The code below has detailed comments. If you do not understand something, please open an issue.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import streamlit as st
import re

# Create a title and a link in the sidebar
with st.sidebar:
    st.markdown("## DeepSeek-R1-Distill-Qwen-7B LLM")
    "[Open source large model guide self-llm](https://github.com/datawhalechina/self-llm.git)"
    # Create a slider to choose the max length, from 0 to 8192, default 8192 (DeepSeek-R1-Distill-Qwen-7B supports a 128K context and can generate up to 8K tokens. We recommend 8192, because thinking needs more output tokens)
    max_length = st.slider("max_length", 0, 8192, 8192, step=1)

# Create a title and a subtitle
st.title("💬 DeepSeek R1 Distill Chatbot")
st.caption("🚀 A streamlit chatbot powered by Self-LLM")

# Define the model path
mode_name_or_path = '/root/autodl-tmp/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'

# Text split function
def split_text(text):
    pattern = re.compile(r' thinking(.*?)</think>(.*)', re.DOTALL) # Define the regex pattern
    match = pattern.search(text) # Match  thinkingthinking process</think>answer
  
    if match: # If the thinking process matched
        think_content = match.group(1).strip() # Get the thinking process
        answer_content = match.group(2).strip() # Get the answer
    else:
        think_content = "" # If no thinking process matched, set an empty string
        answer_content = text.strip() # Return the answer directly
  
    return think_content, answer_content

# Define a function to get the model and tokenizer
@st.cache_resource
def get_model():
    # Get the tokenizer from the pretrained model
    tokenizer = AutoTokenizer.from_pretrained(mode_name_or_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    # Get the model from the pretrained model and set the model parameters
    model = AutoModelForCausalLM.from_pretrained(mode_name_or_path, torch_dtype=torch.bfloat16,  device_map="auto")

    return tokenizer, model

# Load the Qwen2.5 model and tokenizer
tokenizer, model = get_model()

# If there is no "messages" in session_state, create a list with a default message
if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "有什么可以帮您的？"}]

# Loop over all messages in session_state and show them in the chat interface
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# If the user types something in the chat input box, do the following
if prompt := st.chat_input():

    # Show the user input in the chat interface
    st.chat_message("user").write(prompt)

    # Add the user input to the messages list in session_state
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Send the dialogue to the model and get the return
    input_ids = tokenizer.apply_chat_template(st.session_state.messages,tokenize=False,add_generation_prompt=True)
    model_inputs = tokenizer([input_ids], return_tensors="pt").to('cuda')
    generated_ids = model.generate(model_inputs.input_ids,max_new_tokens=max_length)
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    think_content, answer_content = split_text(response) # Call split_text to split the thinking process and the answer
    # Add the model output to the messages list in session_state
    st.session_state.messages.append({"role": "assistant", "content": response})
    # Show the model output in the chat interface
    with st.expander("模型思考过程"):
        st.write(think_content) # Show the model thinking process
    st.chat_message("assistant").write(answer_content) # Show the model answer
    # print(st.session_state) # Print session_state for debugging
```

## Run the demo

Run the command below in the terminal to start the streamlit service. You can change the port with `server.port`.

```bash
streamlit run chatBot.py --server.address 127.0.0.1 --server.port 6006
```

Open the link http://localhost:6006/ in your local browser to see the deployed `WebDemo` chat interface. The result looks like this:

![Streamlit chat WebDemo running in the browser](/images/deepseek-r1-distill-qwen/03-1.webp)
