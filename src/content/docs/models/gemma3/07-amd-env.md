---
title: "Gemma 3 4b-it AMD Environment Setup"
description: "Set up an AMD Strix Halo machine, install the NPU driver, and install and test the Ryzen AI software."
---

## Environment setup

The base environment for this page is:

```
----------------
Windows11
CPU AI 395
内存 128G
----------------
```

> Many thanks to the AMD University Program for its strong support of this open source project. The environment of this project was completed on this machine.

## Chip introduction

The AMD Strix Halo processor is a landmark product. The flagship model, the Ryzen AI Max+ 395, has the strongest integrated graphics ever, and it can easily match a desktop RTX 4060 discrete graphics card. It has a new "Zen5" architecture CPU, an RDNA3.5 architecture GPU, and an XDNA2 architecture NPU. The NPU AI engine has up to 50 TOPS of compute power. The Ryzen AI Max series can pair with up to 128GB LPDDR5X-8000 unified memory, with bandwidth up to 256GB/s. It can assign up to 96GB as dedicated VRAM. So it can run a full hundred-billion-parameter large model such as GPT-OSS-120B directly on the local machine. This is especially good for MoE expert models.

## NPU installation and configuration

### Prerequisites

Ryzen AI software supports AMD processors with a neural processing unit (NPU). See the release notes for the full list of supported configurations.

Before you install the Ryzen AI software, the system must have the dependencies below:

| Dependency | Version requirement |
|--------|---------|
| Windows 11 | build >= 22621.3527 |
| Visual Studio | 2022 |
| cmake | version >= 3.26 |
| Python distribution (Miniforge recommended) | latest version |

⚠ **Important notes**:

* Visual Studio 2022 Community: make sure that the "Desktop development with C++" workload is installed
* Miniforge: make sure that one of the paths below is set in the system PATH environment variable:
  - `path\to\miniforge3\condabin`
  - `path\to\miniforge3\Scripts\`
  - `path\to\miniforge3\`
  
  (Set the system PATH variable in the "System variables" part of the "Environment Variables" window. Open the installer with administrator rights all the time!)

### Install the NPU driver

1. **Download the NPU driver**
   - Download and install NPU driver version 32.0.203.280 or newer
   - Download links:
     * [NPU Driver (Version 32.0.203.280)](https://ryzenai.docs.amd.com/en/latest/inst.html#install-npu-drivers)
     * [NPU Driver (Version 32.0.203.304)](https://ryzenai.docs.amd.com/en/latest/inst.html#install-npu-drivers)

2. **Installation steps**
   - Unzip the downloaded ZIP file
   - Open a terminal in administrator mode
   - Run the `.\npu_sw_installer.exe` file

3. **Verify the installation**
   - Open Task Manager -> Performance -> NPU0
   - Make sure that the NPU MCDM driver is installed correctly:
     * Version: 32.0.203.280, date: 5/16/2025
     * Or version: 32.0.203.304, date: 10/07/2025

### Install the Ryzen AI software

1. **Download the installer**
   - Download the Ryzen AI software installer: `ryzenai-lt-1.6.1.exe`

2. **Run the setup wizard**
   - Run the EXE installer and follow the instructions of the setup wizard:
     * Accept the license agreement terms
     * Give the target folder of the Ryzen AI installation (default: `C:\Program Files\RyzenAI\1.6.1`)
     * Specify the name of the conda environment (default: `ryzen-ai-1.6.1`)

3. **Finish the installation**
   - The Ryzen AI software package is now installed in the conda environment that the installer created

> **Note**: The NuGet package is available for download at [ryzen-ai-1.6.1-nuget.zip](https://ryzenai.docs.amd.com/en/latest/inst.html#install-npu-drivers)

### Test the installation

The Ryzen AI software install folder contains tests that verify that the software is installed correctly. This install test is in the `quicktest` subfolder.

1. **Open a Conda command prompt**
   - Search for "Miniforge Prompt" in the Windows start menu

2. **Activate the Conda environment**
   ```bash
   conda activate <env_name>
   ```
   Here `<env_name>` is the name of the conda environment that the installer created (default `ryzen-ai-1.6.1`)

3. **Run the test**
   ```bash
   cd %RYZEN_AI_INSTALLATION_PATH%/quicktest
   python quicktest.py
   ```

4. **Verify the result**
   - The `quicktest.py` script sets up the environment and runs a simple CNN model
   - On a successful run, you see output like the text below. This means that the model runs on the NPU and the Ryzen AI software installed successfully:
   ```
   [Vitis AI EP] No. of Operators :   NPU   398 VITIS_EP_CPU     2
   [Vitis AI EP] No. of Subgraphs :   NPU     1 Actually running on NPU     1
   Test Passed
   ```

> **Note**: The full path of the Ryzen AI software install folder is stored in the `RYZEN_AI_INSTALLATION_PATH` environment variable.

---
