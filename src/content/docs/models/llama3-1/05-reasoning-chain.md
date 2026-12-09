---
title: "Llama 3.1 8B Instruct o1-like Reasoning Chain"
description: "Serve Llama 3.1 8B Instruct with vLLM and build a Streamlit o1-like reasoning chain app."
---

## **Introduction to the OpenAI o1 Model**

The **OpenAI o1** series models are large language models trained with reinforcement learning for complex reasoning. The o1 model thinks before it answers. It can produce a long internal chain of thought before it responds to the user. The o1 model does well at scientific reasoning. It ranks 89% in programming contests (Codeforces). It ranks in the top 500 in the preliminary selection of the American Invitational Mathematics Examination (AIME). It exceeds human PhD level on the physics, biology, and chemistry problem benchmark (GPQA).

![Benchmark results for the OpenAI o1 model](/images/llama3-1/05-3.webp)

The **OpenAI o1** series models not only improve the usefulness of the model. They also open a new path for the future development of AI technology. Currently, the o1 model has two versions, `o1-preview` and ` o1-mini`. `o1-preview` is suited for solving complex problems in various fields. `o1-mini` is faster, more cost-effective, and better at the code field.

![Comparison of the o1-preview and o1-mini versions](/images/llama3-1/05-4.webp)

Reference documents:

[Reasoning - OpenAI API](https://platform.openai.com/docs/guides/reasoning/quickstart)

[o1 System Card | OpenAI](https://openai.com/index/openai-o1-system-card/)



## Environment Preparation

This article uses the following base environment:

```
----------------
ubuntu 22.04
python 3.12
cuda 12.1
pytorch 2.3.0
----------------
```

> This article assumes that the learner has configured the `Pytorch (cuda)` environment above. If not, install it first.

First change the `pip` source to speed up downloads, then install the dependencies.

```bash
python -m pip install --upgrade pip
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install modelscope==1.18.0
pip install openai==1.46.0
pip install tqdm==4.66.2
pip install transformers==4.44.2
pip install vllm==0.6.1.post2
pip install streamlit==1.38.0
```

> Some learners may hit problems when configuring the environment. We prepared a `LLaMA3.1` environment image on the AutoDL platform. Click the link below and create an `AutoDL` instance directly.
> ***https://www.codewithgpu.com/i/datawhalechina/self-llm/self-llm-llama3.1***



## Model Download

Use the `snapshot_download` function from `modelscope` to download the model. The first argument is the model name. The `cache_dir` argument is the model download path.

First switch to the `autodl-tmp` directory, `cd /root/autodl-tmp`.

Then create a `python` script named `model_download.py` and put the content below in it and save it.

```python
# model_download.py
from modelscope import snapshot_download
model_dir = snapshot_download('LLM-Research/Meta-Llama-3.1-8B-Instruct', cache_dir='/root/autodl-tmp', revision='master')
```

Then run `python model_download.py` in the terminal to start the download. Wait patiently until the model download finishes.

> Note: remember to change `cache_dir` to your own model download path.

![Terminal output showing the model download](/images/llama3-1/05-1.webp)



## **Code Preparation**

#### **Core Code**

Create a file named `app_llama.py` under `/root/autodl-tmp` and put the content below in it. Save the file after pasting.

```python
# app_llama.py
import os
import json
import time
import streamlit as st
from openai import OpenAI

client = OpenAI(
    api_key="sk-xxx",
    base_url="http://localhost:8000/v1",
)

def make_api_call(messages, max_tokens, is_final_answer=False):
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="Llama-3.1-8B-Instruct",
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content
            print(f"Raw API response: {content}")  # Add this line to print the raw response
            try:
                return json.loads(content)
            except json.JSONDecodeError as json_error:
                print(f"JSON解析错误: {json_error}")
                # If JSON parsing fails, return a dictionary with the raw content
                return {
                    "title": "API Response",
                    "content": content,
                    "next_action": "final_answer" if is_final_answer else "continue"
                }
        except Exception as e:
            if attempt == 2:
                return {
                    "title": "Error",
                    "content": f"Failed after 3 attempts. Error: {str(e)}",
                    "next_action": "final_answer"
                }
            time.sleep(1)  # Wait 1 second before retrying

def generate_response(prompt):
    messages = [
        {"role": "system", "content": 
        """
        You are an expert AI assistant that explains your reasoning step by step. For each step, provide a title that describes what you're doing in that step, along with the content. Decide if you need another step or if you're ready to give the final answer. Respond in JSON format with 'title', 'content', and 'next_action' (either 'continue' or 'final_answer') keys. USE AS MANY REASONING STEPS AS POSSIBLE. AT LEAST 3. BE AWARE OF YOUR LIMITATIONS AS AN LLM AND WHAT YOU CAN AND CANNOT DO. IN YOUR REASONING, INCLUDE EXPLORATION OF ALTERNATIVE ANSWERS. CONSIDER YOU MAY BE WRONG, AND IF YOU ARE WRONG IN YOUR REASONING, WHERE IT WOULD BE. FULLY TEST ALL OTHER POSSIBILITIES. YOU CAN BE WRONG. WHEN YOU SAY YOU ARE RE-EXAMINING, ACTUALLY RE-EXAMINE, AND USE ANOTHER APPROACH TO DO SO. DO NOT JUST SAY YOU ARE RE-EXAMINING. USE AT LEAST 3 METHODS TO DERIVE THE ANSWER. USE BEST PRACTICES.

        Example of a valid JSON response:
        ```json
        {
            "title": "Identifying Key Information",
            "content": "To begin solving this problem, we need to carefully examine the given information and identify the crucial elements that will guide our solution process. This involves...",
            "next_action": "continue"
        }```
        Remember again that you analysis should be as concise as possible and DO NOT repeat yourself! USE AS MANY REASONING STEPS AS POSSIBLE!!!
        """
        },
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "I will now think step by step following my instructions, starting at the beginning after decomposing the problem."}
    ]
    
    steps = []
    step_count = 1
    total_thinking_time = 0
    
    while True:
        start_time = time.time()
        step_data = make_api_call(messages, 300)
        end_time = time.time()
        thinking_time = end_time - start_time
        total_thinking_time += thinking_time
        
        title = step_data.get('title', f'Step {step_count}')
        content = step_data.get('content', 'No content provided')
        next_action = step_data.get('next_action', 'continue')
        
        steps.append((f"Step {step_count}: {title}", content, thinking_time))
        
        messages.append({"role": "assistant", "content": json.dumps(step_data)})
        
        if next_action == 'final_answer' or step_count > 25: # At most 25 steps, to prevent infinite thinking. You can adjust this
            break
        
        step_count += 1

        yield steps, None  # Yield the total time at the end

    # Generate the final answer
    messages.append({"role": "user", "content": "Please provide the final answer based on your reasoning above."})
    
    start_time = time.time()
    final_data = make_api_call(messages, 500, is_final_answer=True)
    end_time = time.time()
    thinking_time = end_time - start_time
    total_thinking_time += thinking_time
    
    final_content = final_data.get('content', 'No final content provided')
    steps.append(("最终推理结果", final_content, thinking_time))

    yield steps, total_thinking_time

def main():
    st.set_page_config(page_title="LLaMA3.1 o1-like Reasoning Chain", page_icon="💬", layout="wide")
    
    st.title("LLaMA3.1实现类似o1 model的推理链")
    st.caption("🚀 A streamlit implementation powered by [开源大模型食用指南 self-llm](https://github.com/datawhalechina/self-llm)")
    
    st.markdown("""
    通过vLLM部署调用LLaMA3.1-8B-Instruct并实现类似OpenAI o1 model的长推理链效果以提高对复杂问题的推理准确性。
    """)
    
    # User input query
    user_query = st.text_input("输入问题:", placeholder="e.g., How many Rs are in strawberry?")
    if user_query:
        st.write("正在生成推理链中...")
        
        # Create empty elements to hold the generated text and the total time
        response_container = st.empty()
        time_container = st.empty()
        
        # Generate and show the response
        for steps, total_thinking_time in generate_response(user_query):
            with response_container.container():
                for i, (title, content, thinking_time) in enumerate(steps):
                    if title.startswith("最终推理结果"):
                        st.markdown(f"### {title}")
                        st.markdown(content.replace('\n', '<br>'), unsafe_allow_html=True)
                    else:
                        with st.expander(title, expanded=True):
                            st.markdown(content.replace('\n', '<br>'), unsafe_allow_html=True)
            
            # Show the total time only at the end
            if total_thinking_time is not None:
                time_container.markdown(f"**总推理时间: {total_thinking_time:.2f} 秒**")

if __name__ == "__main__":
    main()
```



#### Implementation Principle

![Diagram of the o1-like reasoning chain](/images/llama3-1/05-5.webp)

**Note:** The code only tries to implement the effect of an **`o1-like`** `Reasoning Chain`. It is not an o1 model that has the built-in `Chain of Thought` ability learned during `pretrain`.



#### Create a Service Compatible with the OpenAI API Interface

`LLaMA` is compatible with the `OpenAI API` protocol, so we can use `vLLM` to create an `OpenAI API` server directly. `vLLM` makes it very easy to deploy a server that implements the `OpenAI API` protocol. By default it starts the server at http://localhost:8000. The server hosts one model at a time and implements the list models, `completions`, and `chat completions` endpoints.

- `completions`: this is the basic text generation task. The model generates a piece of text after the given prompt. This task type is usually used to generate articles, stories, emails, and so on.
- `chat completions`: this is a dialogue-oriented task. The model must understand and generate dialogue. This task type is usually used to build chatbots or dialogue systems.

When creating the server, we can set parameters such as the model name, model path, and chat template.

- The `--host` and `--port` parameters set the address.
- The `--model` parameter sets the model name.
- The `--chat-template` parameter sets the chat template.
- `--served-model-name` sets the name of the served model.
- `--max-model-len` sets the max length of the model.

```bash
python -m vllm.entrypoints.openai.api_server --model /root/autodl-tmp/LLM-Research/Meta-Llama-3.1-8B-Instruct  --served-model-name Llama-3.1-8B-Instruct --max-model-len=18016 --port 8000
```

After loading finishes, you see the information below. That means the service started.

![Terminal output showing the vLLM server started successfully](/images/llama3-1/05-2.webp)



#### Start the Streamlit Interface

```shell
streamlit run /root/autodl-tmp/app_llama.py --server.address 127.0.0.1 --server.port 6003
```

Open the link http://127.0.0.1:6003/ in your local browser. You can then enter the deployed `Streamlit` interface.

We can try the example question, `How many Rs are in strawberry?`, to let the `Llama3.1-8B-Instruct` model with the reasoning chain give a reasoning result.

![Streamlit app showing the reasoning chain output](/images/llama3-1/05-8.webp)

We can see that after **3** steps of reasoning and thinking, the final reasoning result is **correct**. The total reasoning time is still long. This matches the basic features of the o1 model: it trades more reasoning time for higher reasoning accuracy.

**Note:** For comparison, go back to [WebDemo Deployment](/models/llama3-1/03-webdemo) and try the same question. The final result is clearly **wrong**.

![WebDemo giving a wrong answer to the same question](/images/llama3-1/05-7.webp)
