# Self-LLM (English Translation)

An English translation of a selected part of [Self-LLM](https://github.com/datawhalechina/self-llm), an open-source large model usage guide originally written in Chinese by [Datawhale](https://github.com/datawhalechina).

The original guide covers how to deploy, use, and fine-tune open-source large language models. This translation focuses on the `models/` and `models_mlx/` directories. The `models_amd`, `models_ascend`, and `models_musa` directories are not included.

## Contents

### Getting started

| Page | File | Topic |
|---|---|---|
| Introduction | [`src/content/docs/index.mdx`](src/content/docs/index.mdx) | Overview and links |
| General Environment Setup | [`src/content/docs/general-setting.md`](src/content/docs/general-setting.md) | pip and conda mirrors, AutoDL ports, model download, pull requests |

### Models

| Model | Directory | Pages |
|---|---|---|
| Qwen3 | [`src/content/docs/models/qwen3/`](src/content/docs/models/qwen3/) | 11 |
| DeepSeek-R1-Distill-Qwen | [`src/content/docs/models/deepseek-r1-distill-qwen/`](src/content/docs/models/deepseek-r1-distill-qwen/) | 6 |
| Llama 3.1 | [`src/content/docs/models/llama3-1/`](src/content/docs/models/llama3-1/) | 6 |
| LLaMA3 | [`src/content/docs/models/llama3/`](src/content/docs/models/llama3/) | 4 |
| GLM-4 | [`src/content/docs/models/glm-4/`](src/content/docs/models/glm-4/) | 6 |
| ChatGLM | [`src/content/docs/models/chatglm/`](src/content/docs/models/chatglm/) | 7 |
| InternLM2 | [`src/content/docs/models/internlm2/`](src/content/docs/models/internlm2/) | 4 |
| Gemma 3 | [`src/content/docs/models/gemma3/`](src/content/docs/models/gemma3/) | 7 |
| MiniCPM | [`src/content/docs/models/minicpm/`](src/content/docs/models/minicpm/) | 5 |
| Phi-4 | [`src/content/docs/models/phi4/`](src/content/docs/models/phi4/) | 6 |

### MLX (Apple Silicon)

| Page | File | Topic |
|---|---|---|
| Overview | [`src/content/docs/mlx/readme.md`](src/content/docs/mlx/readme.md) | Gradio app and notebooks |
| MLX-LM Introduction | [`src/content/docs/mlx/intro.md`](src/content/docs/mlx/intro.md) | MLX-LM compared with vLLM and CPU inference |

## Website

This repository is an [Astro](https://astro.build) + [Starlight](https://starlight.astro.build) documentation site. It deploys to Cloudflare Workers as static assets.

```bash
npm install
npm run dev      # local dev server
npm run build    # build to dist/
npm run deploy   # build and deploy to Cloudflare
```

## Notes on the translation

- All prose was translated from Chinese to English and rewritten in plain English.
- Code blocks are unchanged from the original, except that Chinese comments inside code were translated to English.
- Chinese example strings inside code blocks are kept verbatim. An English gloss is added when the meaning matters.
- Reference citations are kept verbatim, including Chinese-language sources.
- Translation was produced with AI assistance.

## License

The original Self-LLM guide is licensed under the Apache License 2.0 by Datawhale. This translation follows the same license.
