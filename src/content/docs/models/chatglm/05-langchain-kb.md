---
title: "Build a Knowledge Base Assistant with ChatGLM3-6B and LangChain"
description: "Build a local knowledge base assistant with ChatGLM3-6B, LangChain, and a Chroma vector database."
---

## Environment Setup

On top of the completed ChatGLM3 deployment, you also need to install the dependencies below:

```bash
pip install langchain==0.0.292
pip install gradio==4.4.0
pip install chromadb==0.4.15
pip install sentence-transformers==2.2.2
pip install unstructured==0.10.30
pip install markdown==3.3.7
```

We also need the open source word embedding model [Sentence Transformer](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) (HuggingFace link name: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). You can download its model parameters to the local `/root/autodl-tmp/sentence-transformer` in a way similar to downloading the ChatGLM3 model parameters. In this section, the ChatGLM3-6B model parameter files are stored in the local autodl-tmp/ZhipuAI/chatglm3-6b.

## Knowledge Base Setup

We choose a series of Datawhale open source LLM tutorials as the corpus source, including:

- [Self LLM](https://github.com/datawhalechina/self-llm): an open source LLM tutorial built around open models, for Chinese beginners, based on the AutoDL platform.
- [LLM Universe](https://github.com/datawhalechina/llm-universe): an LLM application development tutorial for beginner developers. It aims to combine a personal knowledge base assistant project and complete the key introduction to LLM development in one course.
- [LLM tutorial for Developers](https://github.com/datawhalechina/prompt-engineering-for-developers): an LLM introduction tutorial for developers. It is based on Andrew Ng's LLM course series.
- [So Large LLM](https://github.com/datawhalechina/so-large-lm): a tutorial on large-scale pretrained language models. It covers data preparation, model construction, training strategy, model evaluation and improvement, and model concerns in security, privacy, environment, and legal ethics.
- [Hugging LLM](https://github.com/datawhalechina/hugging-llm): introduces the principles, use, and applications of ChatGPT. It lowers the barrier so more non-NLP or non-algorithm professionals can use LLM to create value without difficulty.

First we need to clone the open source repositories above to the local machine. You can use the commands below:

```bash
# Enter the data disk
cd /root/autodl-tmp
# Turn on academic resource acceleration
source /etc/network_turbo
# clone the open source repositories above
git clone https://github.com/datawhalechina/self-llm.git
git clone https://github.com/datawhalechina/llm-universe.git
git clone https://github.com/datawhalechina/prompt-engineering-for-developers.git
git clone https://github.com/datawhalechina/so-large-lm.git
git clone https://github.com/datawhalechina/hugging-llm.git
# Turn off academic resource acceleration
unset http_proxy && unset https_proxy
```

Next, to make corpus processing easier, we use all markdown and txt files in the repositories above as the example corpus. Note that you can also add code files to the knowledge base, but you need extra processing for the code file format.

First we find all file paths in the repositories above that meet the condition. We define a function that walks the given folder path recursively and returns all file paths that meet the condition (that is, files with the suffix .md or .txt):

```python
import os 
def get_files(dir_path):
    # args: dir_path, the target folder path
    file_list = []
    for filepath, dirnames, filenames in os.walk(dir_path):
        # the os.walk function walks the given folder recursively
        for filename in filenames:
            # check whether the file type meets the requirement by the suffix
            if filename.endswith(".md"):
                # if it meets the requirement, add its absolute path to the result list
                file_list.append(os.path.join(filepath, filename))
            elif filename.endswith(".txt"):
                file_list.append(os.path.join(filepath, filename))
    return file_list
```

After we get all target file paths, we can use the FileLoader object that LangChain provides to load the target files and get the plain text content parsed from them. Because different file types need different FileLoaders, we check the target file type, call the matching FileLoader, and call the load method of the FileLoader object to get the loaded plain text object:

```python
from tqdm import tqdm
from langchain.document_loaders import UnstructuredFileLoader
from langchain.document_loaders import UnstructuredMarkdownLoader

def get_text(dir_path):
    # args: dir_path, the target folder path
    # first call the function defined above to get the target file path list
    file_lst = get_files(dir_path)
    # docs holds the loaded plain text objects
    docs = []
    # walk all target files
    for one_file in tqdm(file_lst):
        file_type = one_file.split('.')[-1]
        if file_type == 'md':
            loader = UnstructuredMarkdownLoader(one_file)
        elif file_type == 'txt':
            loader = UnstructuredFileLoader(one_file)
        else:
            # skip files that do not meet the condition
            continue
        docs.extend(loader.load())
    return docs
```

With the functions above, the `docs` we get is a list of plain text objects. After we get this list, we can import it into the LangChain framework to build a vector database. To build a vector database from plain text objects, we first split the text into chunks, then vectorize the chunks.

LangChain provides many text splitting tools. Here we use the recursive character splitter and choose a chunk size of 500 and a chunk overlap of 150:

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=150)
split_docs = text_splitter.split_documents(docs)
```

Next we use the open source word embedding model [Sentence Transformer](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) for text vectorization. LangChain provides an interface to directly import a model from the HuggingFace open source community for vectorization:

```python
from langchain.embeddings.huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="autodl-tmp/sentence-transformer")
```

At the same time, we choose Chroma as the vector database. Based on the documents split above and the loaded open source vectorization model, we load the corpus into the vector database under the given path:

```python
from langchain.vectorstores import Chroma

# Define the persistence path
persist_directory = 'data_base/vector_db/chroma'
# Load the database
vectordb = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory=persist_directory  # Lets us save the persist_directory directory to disk
)
# Persist the loaded vector database to disk
vectordb.persist()
```

Here is the combined script for knowledge base setup:

```python
# First import the required third-party libraries
from langchain.document_loaders import UnstructuredFileLoader
from langchain.document_loaders import UnstructuredMarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from tqdm import tqdm
import os

# Function to get file paths
def get_files(dir_path):
    # args: dir_path, the target folder path
    file_list = []
    for filepath, dirnames, filenames in os.walk(dir_path):
        # the os.walk function walks the given folder recursively
        for filename in filenames:
            # check whether the file type meets the requirement by the suffix
            if filename.endswith(".md"):
                # if it meets the requirement, add its absolute path to the result list
                file_list.append(os.path.join(filepath, filename))
            elif filename.endswith(".txt"):
                file_list.append(os.path.join(filepath, filename))
    return file_list

# Function to load files
def get_text(dir_path):
    # args: dir_path, the target folder path
    # first call the function defined above to get the target file path list
    file_lst = get_files(dir_path)
    # docs holds the loaded plain text objects
    docs = []
    # walk all target files
    for one_file in tqdm(file_lst):
        file_type = one_file.split('.')[-1]
        if file_type == 'md':
            loader = UnstructuredMarkdownLoader(one_file)
        elif file_type == 'txt':
            loader = UnstructuredFileLoader(one_file)
        else:
            # skip files that do not meet the condition
            continue
        docs.extend(loader.load())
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
for dir_path in tar_dir:
    docs.extend(get_text(dir_path))

# Split the text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=150)
split_docs = text_splitter.split_documents(docs)

# Load the open source word embedding model
embeddings = HuggingFaceEmbeddings(model_name="autodl-tmp/sentence-transformer")

# Build the vector database
# Define the persistence path
persist_directory = 'data_base/vector_db/chroma'
# Load the database
vectordb = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory=persist_directory  # Lets us save the persist_directory directory to disk
)
# Persist the loaded vector database to disk
vectordb.persist()
```

Run the script above to build a persisted vector database locally. After that, import the database directly, and there is no need to rebuild it.

## Connect ChatGLM to LangChain

To build an LLM application easily, we need to define a custom LLM class based on the locally deployed ChatGLM3-6B, and connect ChatGLM to the LangChain framework. After the custom LLM class is done, you can call the LangChain interface in exactly the same way, without worrying about the differences in the underlying model calls.

A custom LLM class based on the locally deployed ChatGLM3-6B is not complex. We only need a subclass that inherits from the LangChain.llms.base.LLM class, and override the constructor and the `_call` function:

```python
from langchain.llms.base import LLM
from typing import Any, List, Optional
from langchain.callbacks.manager import CallbackManagerForLLMRun
from transformers import AutoTokenizer, AutoModelForCausalLM

class ChatGLM_LLM(LLM):
    # Custom LLM class based on the local model
    tokenizer : AutoTokenizer = None
    model: AutoModelForCausalLM = None

    def __init__(self, model_path :str):
        # model_path: the model path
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

In the class above, we override the constructor and the `_call` function. For the constructor, we load the locally deployed ChatGLM3-6B model as soon as the object is created, so every call does not need to reload the model and take a long time. The `_call` function is the core function of the LLM class. LangChain calls this function to call the LLM. In this function, we call the chat method of the created model to call the model and return the result.

In the full project, we wrap the code above as llm.py, and later import the custom LLM class directly from that file.

## Build the Retrieval QA Chain

LangChain wraps the whole RAG flow by providing a retrieval QA chain object. That is, we can call a `RetrievalQA` object that LangChain provides, fill in the built database and the custom LLM as arguments at initialization, and complete the whole retrieval-augmented QA flow easily. LangChain automatically runs the whole flow: retrieve based on the user question, get related documents, join them into a suitable prompt, and hand them to the LLM for QA.

First we need to import the vector database built above. We can load the built database directly through Chroma and the word embedding model defined above:

```python
from langchain.vectorstores import Chroma
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
import os

# Define Embeddings
embeddings = HuggingFaceEmbeddings(model_name="autodl-tmp/sentence-transformer")

# Vector database persistence path
persist_directory = 'data_base/vector_db/chroma'

# Load the database
vectordb = Chroma(
    persist_directory=persist_directory, 
    embedding_function=embeddings
)
```

The `vectordb` object from the code above is our built vector database object. It can run semantic vector retrieval for the user `query` and get knowledge snippets related to the user question.

Next we create an LLM object custom based on ChatGLM3-6B:

```python
from LLM import ChatGLM_LLM
llm = ChatGLM_LLM(model_path = "autodl-tmp/ZhipuAI/chatglm3-6b")
llm.predict("你是谁")
```

To build the retrieval QA chain, we also need a Prompt Template. This template is based on a string with variables. After retrieval, LangChain fills the retrieved document snippets into the template variables, and builds a prompt with knowledge. We can create this template object based on the LangChain Template base class:

```python
from langchain.prompts import PromptTemplate

# Our prompt template
template = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答案。尽量使答案简明扼要。总是在回答的最后说“谢谢你的提问！”。
{context}
问题: {question}
有用的回答:"""

# Call the LangChain method to create a Template object with the context and question variables. At call time, the retrieved document snippets and the user question fill these two variables
QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context","question"],template=template)
```

Finally, we can call the retrieval QA chain constructor that LangChain provides. Based on our custom LLM, Prompt Template, and vector knowledge base, we build a retrieval QA chain:

```python
from langchain.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(llm,retriever=vectordb.as_retriever(),return_source_documents=True,chain_type_kwargs={"prompt":QA_CHAIN_PROMPT})
```

The `qa_chain` object from the code above implements our core function, a professional knowledge base assistant based on the model. We can compare the QA results of the retrieval QA chain and the plain LLM:

```python
# Retrieval QA chain answer
question = "什么是 Self LLM"
result = qa_chain({"query": question})
print("检索问答链回答 question 的结果：")
print(result["result"])

# LLM only answer
result_2 = llm(question)
print("大模型回答 question 的结果：")
print(result_2)
```

## Deploy the Web Demo

After the core function is done, we can deploy it to a web page with the Gradio framework, and build a small Demo for easy testing and use.

First we wrap the code above as a function that returns the built retrieval QA chain object. We call this function at the moment Gradio starts to get the retrieval QA chain object, and then use that object for QA, so the model does not reload each time:

```python

from langchain.vectorstores import Chroma
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
import os
from LLM import ChatGLM_LLM
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

def load_chain():
    # Load the QA chain
    # Define Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="autodl-tmp/sentence-transformer")

    # Vector database persistence path
    persist_directory = 'data_base/vector_db/chroma'

    # Load the database
    vectordb = Chroma(
        persist_directory=persist_directory,  # Lets us save the persist_directory directory to disk
        embedding_function=embeddings
    )

    # Load the custom LLM
    llm = ChatGLM_LLM(model_path = "autodl-tmp/ZhipuAI/chatglm3-6b")

    # Define a Prompt Template
    template = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答
    案。尽量使答案简明扼要。总是在回答的最后说“谢谢你的提问！”。
    {context}
    问题: {question}
    有用的回答:"""

    QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context","question"],template=template)

    # Run the chain
    qa_chain = RetrievalQA.from_chain_type(llm,retriever=vectordb.as_retriever(),return_source_documents=True,chain_type_kwargs={"prompt":QA_CHAIN_PROMPT})
    
    return qa_chain
```

Next we define a class that loads and stores the retrieval QA chain, and answers from the web interface by calling the retrieval QA chain:

```python
class Model_center():
    """
    Object that stores the retrieval QA chain 
    """
    def __init__(self):
        # Constructor that loads the retrieval QA chain
        self.chain = load_chain()

    def qa_chain_self_answer(self, question: str, chat_history: list = []):
        """
        Call the QA chain to answer
        """
        if question == None or len(question) < 1:
            return "", chat_history
        try:
            chat_history.append(
                (question, self.chain({"query": question})["result"]))
            # Append the QA result directly to the chat history, and Gradio displays it
            return "", chat_history
        except Exception as e:
            return e, chat_history

```

Then, following the Gradio framework usage, we create a web interface and bind the click action to the answer method of the class above:

```python
import gradio as gr

# Create the core function object
model_center = Model_center()
# Create a web interface
block = gr.Blocks()
with block as demo:
    with gr.Row(equal_height=True):   
        with gr.Column(scale=15):
            # Page title to show
            gr.Markdown("""<h1><center>Self LLM</center></h1>
                <center>Self LLM</center>
                """)

    with gr.Row():
        with gr.Column(scale=4):
            # Create a chatbot object
            chatbot = gr.Chatbot(height=450, show_copy_button=True)
            # Create a text box component to enter the prompt.
            msg = gr.Textbox(label="Prompt/问题")

            with gr.Row():
                # Create the submit button.
                db_wo_his_btn = gr.Button("Chat")
            with gr.Row():
                # Create a clear button to clear the content of the chatbot component.
                clear = gr.ClearButton(
                    components=[chatbot], value="Clear console")
                
        # Set the click event of the button. On click, it calls the qa_chain_self_answer function defined above with the user message and the chat history, then updates the text box and the chatbot component.
        db_wo_his_btn.click(model_center.qa_chain_self_answer, inputs=[
                            msg, chatbot], outputs=[msg, chatbot])
        
    gr.Markdown("""提醒：<br>
    1. 初始化数据库时间可能较长，请耐心等待。
    2. 使用中如果出现异常，将会在文本输入框进行展示，请不要惊慌。 <br>
    """)
gr.close_all()
# Start directly
demo.launch()
```

Wrap the code above as a run_gradio.py script and run it with the python command. This starts the knowledge base assistant Web Demo locally. It runs on port 7860 by default. Map the server port to the local port in a way similar to deployment to access it:

![Screenshot of the knowledge base assistant web demo](/images/chatglm/image-9.webp)
