---
title: "Qwen3 on Windows with LM Studio"
description: "Install LM Studio on Windows, download or sideload Qwen3-8B, chat with it, and call it through the local OpenAI API."
---

## 1. Introduction

Running large language models (LLMs) locally is now a popular choice for many developers and hobbyists. It offers privacy, customization, and offline use. Tools like Ollama give you a strong command-line interface to manage and run local models. **LM Studio** is an attractive alternative for users who want a more graphical, intuitive experience.

Compared with Ollama, LM Studio has a **richer user interface**, the same **strong model ecosystem support**, and an **easier first-run experience**. One clear strength is that it fits **offline deployment and use** of large models well. This makes it an excellent local LLM application.

This guide walks you through LM Studio step by step. It covers:

1. **Download and install**: get and install the LM Studio application quickly.
2. **Model download (online)**: search, choose (with a hardware-based recommendation), and download a model inside the LM Studio interface, using Qwen3-8B as the example.
3. **Model install (offline)**: for users with a poor network or who want to manage model files by hand, download the model files from ModelScope and place them into the LM Studio model library correctly.
4. **Model test**: chat with the downloaded Qwen3-8B model through the built-in chat interface.
5. **Local API call**: set up the LM Studio local server and call the loaded Qwen3-8B model through the API with Python and the OpenAI library.

Whether you are new to local LLMs or you want a tool with a friendly interface and offline support, this guide helps you start with LM Studio and deploy and call a strong model like Qwen3-8B. Let us begin.

## 2. Start LM Studio

Compared with ollama, LM Studio has a richer interface, the same strong model ecosystem, and an easier interaction experience. In an offline environment, it is a very good local LLM application.

### 2.1 Download LM Studio

Go to the LM Studio site https://lmstudio.ai/ and click download.

![Download page of the LM Studio site](/images/qwen3/03-01.webp)

To install, just follow the steps and click next.

### 2.2 Download a model

Here we use Qwen3-8B as the example to install and use.

1. Open the magnifier in the lower left corner to search for a model.
2. Enter deepseek, find the Qwen3-8B version, and choose the green rocket model. (A short note: LM Studio recommends models based on your computer setup. A green rocket runs very smoothly. No rocket runs slowly. A red mark means it cannot run at all.)
3. After you choose, click download in the lower right corner.

![Model search for Qwen3-8B](/images/qwen3/03-02.webp)![Download button for the model](/images/qwen3/03-03.webp)

### 2.3 Offline install

Some users have a poor network and slow download speeds. You can use the matching version from ModelScope instead.

1. Find the LM Studio model storage path as shown below.

![LM Studio model storage path](/images/qwen3/03-04.webp)

2. Create a Qwen3-8B-GGUF folder under the \lmstudio-community directory.

![Create Qwen3-8B-GGUF folder](/images/qwen3/03-05.webp)

3. Go to ModelScope and download the matching model file. The link is below:

https://www.modelscope.cn/models/unsloth/Qwen3-8B-GGUF/files

My computer has a 4070ti, so it can run all models. I choose the Q8 quantized file: Qwen3-8B-Q8_0.gguf. If you have 8G of VRAM, use Q4 (Qwen3-8B-Q4_K_M.gguf) or Q3 (Qwen3-8B-Q3_K_M.gguf).

![Quantized model files on ModelScope](/images/qwen3/03-06.webp)

4. Download the file and put it into the Qwen3-8B-GGUF folder.

![Downloaded file in the model folder](/images/qwen3/03-07.webp)

5. Open the LM Studio interface again and you can see the model loaded successfully.

![Model shows up in LM Studio](/images/qwen3/03-08.webp)

### 2.4 Model test

1. First click the yellow chat tab, then click "Select a model to load". In the dropdown, use Qwen3-8b.

![Select a model to load](/images/qwen3/03-09.webp)![Choose Qwen3-8b in the dropdown](/images/qwen3/03-10.webp)

2. You can now use the Qwen3 model quickly through this chat.

![Chat with the Qwen3 model](/images/qwen3/03-11.webp)

## 3. Call the local Qwen3 API

### 3.1 Prepare the python and Openai environment

Make sure the python version is above 3.7 and install the openai library.

> python>=3.7
>
> pip install Openai

### 3.2 Configure lmstudio

1. Open the green terminal module, then click Setting to start the setup. Turn on Serve on Local Network.

![Turn on Serve on Local Network](/images/qwen3/03-12.webp)

2. Then select and start a model.

![Select and start a model](/images/qwen3/03-13.webp)

3. In the area on the right, you can see the current model name and address. You need these later.

![Model name and address in the right panel](/images/qwen3/03-14.webp)

### 3.3 Open a python code editor and test the qwen3 api call

```python
from openai import OpenAI

# Point to the local server
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

completion = client.chat.completions.create(
  model="qwen3-8b",
  messages=[
    {"role": "system", "content": "你是一个回答我日常问题的ai辅助机器人"},
    {"role": "user", "content": "如何做宫保鸡丁。"}
  ],
  temperature=0.7,
)

print(completion.choices[0].message.content)
```

The code is above. The main model is qwen3-8b, and lmstudio runs at the address above. Because it is local, it can be localhost. If you are on a LAN, use the LAN IP, which is the IP above.

The result is below. At this point we finished the Qwen3 local deployment and call task.

```markdown
 thinking

好的，用户问的是“如何做宫保鸡丁”。首先，我需要确认用户的需求是什么。可能他们想尝试在家做这道菜，或者对烹饪感兴趣。 接下来，我要考虑用户的背景，可能是初学者，所以步骤要详细易懂。

然后，我会回忆宫保鸡丁的基本材料和做法。记得主要食材是鸡肉、花生、辣椒等，调料有花椒、酱油、醋等。需要分步骤说明， 比如准备食材、腌制鸡肉、炒制过程等。

还要注意用户可能的疑问点，比如火候控制、调味比例，或者是否有替代食材。例如，有些人可能对花生过敏，或者没有花椒，是 否可以用其他香料代替。不过用户的问题比较直接，可能不需要涉及太多变通建议。

另外，要确保步骤清晰，避免专业术语过多，让初学者也能理解。同时提醒一些常见问题，比如鸡肉容易过老，需要控制火候；辣 椒和花椒的用量根据口味调整等。最后，可以加上小贴士，比如使用鸡腿肉更嫩，或者用淀粉腌制增加口感。

检查是否有遗漏的步骤或材料，确保所有必要的信息都包含在内。还要注意语言简洁明了，结构清晰，分点列出方便用户操作。最 后，确认回答是否符合用户的期望，是否需要进一步的帮助，比如视频教程链接或其他资源。

</think>

以下是制作宫保鸡丁的详细步骤：

\---

### **【材料准备】**

- 鸡胸肉/鸡腿肉 300g
- 花生米（或腰果）50g
- 干辣椒 8-10个（根据口味调整）
- 芹菜/青椒 适量（可选）
- 大蒜 3瓣
- 生姜 少许
- 花椒 1小把（约10粒）
- 酱油 2勺
- 醋 1勺
- 糖 1勺
- 料酒 1勺
- 淀粉 1勺（腌制鸡肉用）
- 盐、食用油 适量

\---

### **【步骤详解】**

#### **1. 处理食材**

- **鸡肉**：切丁，加入料酒、盐、淀粉抓匀腌制10分钟。
- **花生米**：提前用油炸至金黄酥脆（或水煮后晾干），备用。
- **辣椒**：剪成小段，去籽（若喜欢辣味可保留）。
- **蒜姜**：切片或末；芹菜/青椒切丁。

#### **2. 调制酱汁**

将以下调料混合成酱汁：

- 酱油 2勺
- 醋 1勺
- 糖 1勺
- 料酒 1勺
- 淀粉 1勺（增加浓稠度）
- 少许盐调味。

#### **3. 炒制过程**

1. **热锅凉油**：放入花椒，小火煸出香味后捞出（或保留）。
2. **炒鸡丁**：加入腌好的鸡肉快速翻炒至变色，盛出备用。
3. **炒配料**：用余油爆香蒜姜、干辣椒，加入芹菜/青椒炒软。
4. **混合食材**：倒入鸡丁、花生米，翻炒均匀。
5. **淋酱汁**：将调好的酱汁倒入锅中，快速翻炒收汁。
6. **出锅装盘**：最后撒上葱花或香菜点缀。

\---

### **【小贴士】**

1. **鸡肉选择**：鸡腿肉更嫩滑，鸡胸肉需切薄片避免柴。
2. **火候控制**：炒鸡丁时用大火快炒，避免过老。
3. **辣度调整**：干辣椒可换成小米椒或青椒，根据个人口味增减。
4. **酱汁比例**：糖和醋的比例为1:1，酸甜平衡是关键。

\---

### **【成品特点】**

- 鸡丁鲜嫩，花生酥脆，酱汁浓郁微辣，口感层次丰富。

如果你需要视频教程或替代食材建议（如素食版），可以告诉我哦！ 😊
```
