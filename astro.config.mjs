// @ts-check
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { rehypeImageOptimize } from './src/plugins/rehype-image-optimize.mjs';

// https://astro.build/config
export default defineConfig({
	site: 'https://self-llm-en.hoangdung24.workers.dev',
	markdown: {
		// Sätteri, Astro 7's default processor, has no remark/rehype hooks, so switch
		// to unified to get remark-math + rehype-katex for KaTeX math blocks.
		processor: unified({
			remarkPlugins: [remarkMath],
			rehypePlugins: [
				[rehypeImageOptimize, { publicDir: 'public' }],
				rehypeKatex,
			],
		}),
	},
	build: {
		// Inline all page CSS into the HTML. The stylesheet is ~18KB of
		// render-blocking CSS on every page, so a request costs more than the bytes.
		inlineStylesheets: 'always',
	},
	integrations: [
		starlight({
			title: 'Self-LLM',
			description: 'English translation of the Self-LLM open-source large model usage guide (datawhalechina/self-llm)',
			customCss: ['./src/styles/custom.css'],
			// favicon.ico is the fallback for browsers and crawlers that ignore the
			// PNG <link> tags added in Head.astro.
			favicon: '/favicon.ico',
			components: {
				// Injects the font preload <link> into every page's <head>.
				Head: './src/components/Head.astro',
			},
			social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/datawhalechina/self-llm' }],
			sidebar: [
				{
					label: 'Start Here',
					items: [
						{ label: 'Introduction', slug: 'index' },
						{ label: 'General Environment Setup', slug: 'general-setting' },
					],
				},
				{
					label: 'Models',
					items: [
						{ label: 'Qwen3', items: [
							{ label: 'Model Structure Explained', slug: 'models/qwen3/01-model-structure' },
							{ label: 'vLLM Deployment and Serving', slug: 'models/qwen3/02-vllm-deploy' },
							{ label: 'Windows LMStudio Deployment', slug: 'models/qwen3/03-windows-lmstudio' },
							{ label: 'EvalScope IQ and EQ Evaluation', slug: 'models/qwen3/04-evalscope' },
							{ label: 'LoRA Fine-Tuning with SwanLab', slug: 'models/qwen3/05-lora-swanlab' },
							{ label: '30B-A3B Fine-Tuning with SwanLab', slug: 'models/qwen3/06-30b-a3b-finetune' },
							{ label: 'Qwen3-Think Explained', slug: 'models/qwen3/07-think-explained' },
							{ label: 'What the 0.6B Model Is For', slug: 'models/qwen3/08-small-model' },
							{ label: '1.7B Medical Dialogue Fine-Tuning', slug: 'models/qwen3/09-medical-finetune' },
							{ label: '8B GRPO Fine-Tuning with SwanLab', slug: 'models/qwen3/10-grpo-swanlab' },
							{ label: 'AMD Deployment and Serving', slug: 'models/qwen3/11-amd-deploy' },
						]},
						{ label: 'DeepSeek-R1-Distill-Qwen', items: [
							{ label: 'Overview', slug: 'models/deepseek-r1-distill-qwen/readme' },
							{ label: 'FastAPI Deployment and Serving', slug: 'models/deepseek-r1-distill-qwen/01-fastapi' },
							{ label: 'LangChain Integration', slug: 'models/deepseek-r1-distill-qwen/02-langchain' },
							{ label: 'WebDemo Deployment', slug: 'models/deepseek-r1-distill-qwen/03-webdemo' },
							{ label: 'vLLM Deployment and Serving', slug: 'models/deepseek-r1-distill-qwen/04-vllm' },
							{ label: '0528 Qwen3-8B GRPO with SwanLab', slug: 'models/deepseek-r1-distill-qwen/05-grpo-swanlab' },
						]},
						{ label: 'Llama 3.1', items: [
							{ label: 'FastAPI Deployment and Serving', slug: 'models/llama3-1/01-fastapi' },
							{ label: 'LangChain Integration', slug: 'models/llama3-1/02-langchain' },
							{ label: 'WebDemo Deployment', slug: 'models/llama3-1/03-webdemo' },
							{ label: 'LoRA Fine-Tuning', slug: 'models/llama3-1/04-lora' },
							{ label: 'o1-like Reasoning Chain', slug: 'models/llama3-1/05-reasoning-chain' },
							{ label: 'Convert to GGUF and Run with Ollama', slug: 'models/llama3-1/06-gguf-ollama' },
						]},
						{ label: 'LLaMA3', items: [
							{ label: 'FastAPI Deployment and Serving', slug: 'models/llama3/01-fastapi' },
							{ label: 'LangChain Integration', slug: 'models/llama3/02-langchain' },
							{ label: 'WebDemo Deployment', slug: 'models/llama3/03-webdemo' },
							{ label: 'LoRA Fine-Tuning', slug: 'models/llama3/04-lora' },
						]},
						{ label: 'GLM-4', items: [
							{ label: '9B-chat FastAPI Deployment and Serving', slug: 'models/glm-4/01-fastapi' },
							{ label: '9B-chat LangChain Integration', slug: 'models/glm-4/02-langchain' },
							{ label: '9B-chat WebDemo', slug: 'models/glm-4/03-webdemo' },
							{ label: '9B-chat vLLM Deployment and Serving', slug: 'models/glm-4/04-vllm' },
							{ label: '9B-chat LoRA Fine-Tuning', slug: 'models/glm-4/05-lora' },
							{ label: '9B-chat-hf LoRA Fine-Tuning', slug: 'models/glm-4/05-lora-hf' },
						]},
						{ label: 'ChatGLM', items: [
							{ label: 'ChatGLM3-6B Transformer Deployment', slug: 'models/chatglm/01-transformer' },
							{ label: 'ChatGLM3-6B FastAPI Deployment', slug: 'models/chatglm/02-fastapi' },
							{ label: 'ChatGLM3-6B-chat', slug: 'models/chatglm/03-chat' },
							{ label: 'ChatGLM3-6B Code Interpreter', slug: 'models/chatglm/04-code-interpreter' },
							{ label: 'ChatGLM3-6B Knowledge Base with LangChain', slug: 'models/chatglm/05-langchain-kb' },
							{ label: 'ChatGLM3-6B LoRA Fine-Tuning', slug: 'models/chatglm/06-lora' },
							{ label: 'Extra: ChatGLM3-6B Pipeline', slug: 'models/chatglm/extra-pipeline' },
						]},
						{ label: 'InternLM2', items: [
							{ label: '7B-chat FastAPI Deployment', slug: 'models/internlm2/01-fastapi' },
							{ label: '7B-chat LangChain Integration', slug: 'models/internlm2/02-langchain' },
							{ label: '7B-chat WebDemo Deployment', slug: 'models/internlm2/03-webdemo' },
							{ label: '7B-chat XTuner QLoRA Fine-Tuning', slug: 'models/internlm2/04-xtuner-qlora' },
						]},
						{ label: 'Gemma 3', items: [
							{ label: '4b-it FastAPI Deployment and Serving', slug: 'models/gemma3/01-fastapi' },
							{ label: '4b-it Ollama + Open WebUI Deployment', slug: 'models/gemma3/03-ollama-openwebui' },
							{ label: '4b EvalScope IQ and EQ Evaluation', slug: 'models/gemma3/04-evalscope' },
							{ label: '4b-it LoRA Fine-Tuning', slug: 'models/gemma3/05-lora' },
							{ label: '4b-it GRPO Fine-Tuning with SwanLab', slug: 'models/gemma3/06-grpo-swanlab' },
							{ label: '4b-it AMD Environment Setup', slug: 'models/gemma3/07-amd-env' },
							{ label: '4b-it Model Service Deployment', slug: 'models/gemma3/08-service-deploy' },
						]},
						{ label: 'MiniCPM', items: [
							{ label: '2B-chat FastAPI Deployment and Serving', slug: 'models/minicpm/01-fastapi' },
							{ label: '2B-chat LoRA and Full Fine-Tuning', slug: 'models/minicpm/02-lora-full' },
							{ label: '2B-chat WebDemo Deployment', slug: 'models/minicpm/03-webdemo' },
							{ label: '2B-chat LangChain Integration', slug: 'models/minicpm/04-langchain' },
							{ label: '2B-chat Transformers Deployment', slug: 'models/minicpm/05-transformers' },
						]},
						{ label: 'Phi-4', items: [
							{ label: 'FastAPI Deployment and Serving', slug: 'models/phi4/01-fastapi' },
							{ label: 'LangChain Integration', slug: 'models/phi4/02-langchain' },
							{ label: 'WebDemo Deployment', slug: 'models/phi4/03-webdemo' },
							{ label: 'LoRA Fine-Tuning', slug: 'models/phi4/04-lora' },
							{ label: 'LoRA Fine-Tuning for Named Entity Recognition', slug: 'models/phi4/05-lora-ner' },
							{ label: 'GRPO with SwanLab', slug: 'models/phi4/06-grpo-swanlab' },
						]},
					],
				},
				{
					label: 'MLX (Apple Silicon)',
					items: [
						{ label: 'Overview', slug: 'mlx/readme' },
						{ label: 'MLX-LM Introduction', slug: 'mlx/intro' },
					],
				},
			],
		}),
		sitemap({
			// This is a static docs site with no per-page dates, so stamp every
			// URL with the build date. A date that moves on each deploy tells
			// crawlers the content may have changed.
			serialize(item) {
				return { ...item, lastmod: new Date().toISOString() };
			},
		}),
	],
});
