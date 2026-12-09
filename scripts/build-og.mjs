/**
 * Open Graph image generator.
 * Produces public/og.png (1200x630) from the site icon plus a title block.
 * Run after changing branding: `node scripts/build-og.mjs`.
 */
import sharp from 'sharp';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.join(root, '..');

const WIDTH = 1200;
const HEIGHT = 630;
const PURPLE = '#3b0d5c';
const PURPLE_LIGHT = '#54176c';
const ORANGE = '#fd720f';
const WHITE = '#ffffff';

// Icon rendered at 300px, then placed on the left.
const iconSize = 300;
const icon = await sharp(path.join(projectRoot, 'public/favicon-512x512.png'))
	.resize(iconSize, iconSize)
	.png()
	.toBuffer();

const text = `
<svg width="${WIDTH}" height="${HEIGHT}" xmlns="http://www.w3.org/2000/svg">
	<text x="470" y="250" font-family="Arial Black, Arial, sans-serif" font-weight="900"
		font-size="86" fill="${WHITE}">Self-LLM</text>
	<text x="474" y="305" font-family="Arial, sans-serif" font-weight="700"
		font-size="34" fill="${ORANGE}">Open-Source Large Model Usage Guide</text>
	<text x="474" y="365" font-family="Arial, sans-serif" font-weight="400"
		font-size="27" fill="${WHITE}" opacity="0.9">Deploy, serve, and fine-tune open models</text>
	<text x="474" y="402" font-family="Arial, sans-serif" font-weight="400"
		font-size="27" fill="${WHITE}" opacity="0.9">in English: vLLM, LoRA, GRPO, MLX, AMD</text>
	<text x="474" y="470" font-family="Arial, sans-serif" font-weight="400"
		font-size="24" fill="${ORANGE}" opacity="0.95">self-llm-en — English translation of datawhalechina/self-llm</text>
</svg>`;

const background = `
<svg width="${WIDTH}" height="${HEIGHT}" xmlns="http://www.w3.org/2000/svg">
	<defs>
		<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
			<stop offset="0" stop-color="${PURPLE}"/>
			<stop offset="1" stop-color="${PURPLE_LIGHT}"/>
		</linearGradient>
	</defs>
	<rect width="${WIDTH}" height="${HEIGHT}" fill="url(#bg)"/>
	<circle cx="1080" cy="90" r="180" fill="${ORANGE}" opacity="0.12"/>
	<circle cx="90" cy="580" r="160" fill="${ORANGE}" opacity="0.10"/>
</svg>`;

await sharp(Buffer.from(background))
	.composite([
		{ input: icon, left: 120, top: (HEIGHT - iconSize) / 2 },
		{ input: Buffer.from(text), left: 0, top: 0 },
	])
	.png()
	.toFile(path.join(projectRoot, 'public/og.png'));

console.log('Wrote public/og.png (1200x630).');
