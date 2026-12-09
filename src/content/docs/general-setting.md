---
title: "General Environment Setup"
description: "Shared setup for the Self-LLM lessons: pip and conda mirrors, opening AutoDL ports, downloading model weights, and sending a pull request."
---

Most Self-LLM lessons assume the setup on this page. Do this setup first.

## pip and conda mirrors

A mirror makes package downloads faster in some networks. The full details are at [MirrorZ Help](https://help.mirrors.cernet.edu.cn/).

### pip mirror

To use a mirror for one install only, pass the mirror with `-i`. `some-package` is the package you want.

```shell
pip install -i https://mirrors.cernet.edu.cn/pypi/web/simple some-package
```

To set the mirror as the default, first upgrade pip to version 10.0.0 or later. Then run the command below. The setting changes the `global.index-url` value.

```shell
python -m pip install --upgrade pip
pip config set global.index-url https://mirrors.cernet.edu.cn/pypi/web/simple
```

If your default source is slow, upgrade pip through a mirror for one run.

```shell
python -m pip install -i https://mirrors.cernet.edu.cn/pypi/web/simple --upgrade pip
```

### conda mirror

The mirror site provides the Anaconda repository and third-party channels, such as conda-forge, msys2, and pytorch. On every operating system you use them by changing the `.condarc` file in your home directory.

The `.condarc` location for each system:

- Linux: `${HOME}/.condarc`
- macOS: `${HOME}/.condarc`
- Windows: `C:\Users\<YourUserName>\.condarc`

Note: On Windows you cannot create a file named `.condarc` directly. Run `conda config --set show_channel_urls yes` first. That command creates the file. Then edit it.

## Open an AutoDL port

This step maps a port on the AutoDL server to your local machine. The example maps port `6006` to [http://localhost:6006](http://localhost:6006/). The demos in this guide use the same method.

![The AutoDL port mapping dialog](/images/general-setting/端口映射.webp)

## Download model weights

There are several ways to download a model. Pick the one that matches your network.

### Hugging Face

Use the official `huggingface-cli` command line tool. Install the dependency first.

```shell
pip install -U huggingface_hub
```

Then create a Python file, paste the code below, and run it.

- `resume-download`: continue an interrupted download.
- `local-dir`: the local storage path. On Linux, give an absolute path.

```python
import os

# Download the model
os.system('huggingface-cli download --resume-download internlm/internlm-chat-7b --local-dir your_path')
```

### Hugging Face mirror

This works the same as Hugging Face. You only add the mirror address. Install the dependency first.

```shell
pip install -U huggingface_hub
```

Then create a Python file, paste the code below, and run it.

- `resume-download`: continue an interrupted download.
- `local-dir`: the local storage path. On Linux, give an absolute path.

```python
import os

# Set the environment variable
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# Download the model
os.system('huggingface-cli download --resume-download internlm/internlm-chat-7b --local-dir your_path')
```

More about the mirror is at [HF Mirror](https://hf-mirror.com/).

### ModelScope

Use the `snapshot_download` function in `modelscope`. The first argument is the model name. The `cache_dir` argument is the download path.

Note: Give `cache_dir` an absolute path.

Install the dependencies:

```shell
pip install modelscope
pip install transformers
```

Create a Python file in the current directory, paste the code below, and run it.

```python
import torch
from modelscope import snapshot_download, AutoModel, AutoTokenizer
import os
model_dir = snapshot_download('Shanghai_AI_Laboratory/internlm-chat-7b', cache_dir='your path', revision='master')
```

### git-lfs

Go to [git-lfs](https://git-lfs.com/) and download the installer. Install `git-lfs`. Then run `git lfs install` in the terminal. Now you can download a model with `git-lfs`. This method needs a reliable connection to the model host.

```shell
git clone https://huggingface.co/internlm/internlm-7b
```

### OpenXLab

OpenXLab downloads the model weight files directly. You give the model repository address, the file names, and the download location.

Install the dependency first.

```shell
pip install -U openxlab
```

Then use the `download` function to fetch the model from the model center.

```python
from openxlab.model import download
download(model_repo='OpenLMLab/InternLM-7b', model_name='InternLM-7b', output='your local path')
```

## Send an issue or a pull request

This section explains how to report a problem or change the repository on GitHub.

### Open an issue or a pull request from scratch

Usually you open an issue first. The issue describes your problem or your idea, so the maintainers can confirm that your work fits the project. This step is optional. You can also fork the repository and send a pull request directly.

The steps to open an issue are shown below.

![The Issues tab on GitHub](/images/general-setting/Issue1.webp)
![The New issue button](/images/general-setting/Issue2.webp)

Fork the repository. Make your changes in your own fork. Then open a pull request from your fork to merge your changes into the original repository.

### Edit files in a fork

#### The web interface

![New folder and file changes on the GitHub web interface](https://img-blog.csdnimg.cn/234d639b34dd4f79a36d02f071b2551c.png)

Type the folder name. Then press `/`. GitHub creates the folder. Create a `readme` file inside it. You can delete the file later.

![Uploading a file to a folder](https://img-blog.csdnimg.cn/d16bf9cc913948ee998b282a40fc3f0e.png)

To upload files you prepared locally, click `upload`.

![The file upload dialog](https://img-blog.csdnimg.cn/c015d60e8aff482da1f7bdc02a83398d.png)

To delete a folder or a file, click the three dots, then click `delete`.

![The delete option in the file menu](https://img-blog.csdnimg.cn/04c0be5f42a949748c9a562ff1ca4848.png)

#### The Git command line

Find your fork repository URL first.

![Where to find the fork repository URL](/images/general-setting/PR5.webp)

```shell
git clone 'your/fork_repo_url'  # Clone to your local machine
cd /path/to/your/local/folder  # Enter your local folder
```

Now you can add, delete, or change files in your local fork. After the changes, use `git bash`:

![Running git bash](/images/general-setting/PR6.webp)

```shell
git init  # Initialize as a Git repository

git add .  # Add all files in the folder to the staging area
git commit -m "Added new folder"  # Replace with your commit message

git remote add origin 'your/fork_repo_url'  # Link the local repository to the remote fork
git push -u origin master  # Push to the master branch of the remote
```

Your local changes are now pushed to your fork.

### Open the pull request

Open the pull request from your fork. Click `new pull request`. Check the repository names for `base` and `head`. `base` is the original repository that accepts the change. `head` is your fork with the change. Then submit.

![The New pull request button](https://img-blog.csdnimg.cn/6ffa7bee20a545078ec11b811af254d4.png)

![The Comparing changes page](https://img-blog.csdnimg.cn/0a4fc2a5bf7645658da5c29594c8d3fa.png)

### Sync your fork with the original repository

If the original repository changed after you forked it, sync your fork first.

```shell
git remote add upstream https://github.com/original-owner/original-repository.git
# Add the original repository as a remote
git fetch upstream  # Fetch the updates from the original repository
git checkout master  # Switch to the master branch
git merge upstream/master  # Merge the updates from the original repository
git push origin master  # Push the merged code to your repository
```

### Note

If `push` fails to connect, use SSH.

```shell
git remote add origin git@github.com:username/repo.git
```

Then run `push` again.

### Pull request steps in short

If you changed files in your fork and want to send a pull request to the original repository:

1. Open your fork repository. Find the Pull requests tab at the top of the page and click it.
2. Click the New pull request button in the top right corner.
3. On the Comparing changes page, two dropdown menus appear. The left one is your fork. The right one is the original repository. Make sure that the correct repositories are selected. Choose the branch to submit, usually `master`.
4. Click the Create pull request button. Write a short title and a description of the change.
5. Check the change. Then click Create pull request to submit.
