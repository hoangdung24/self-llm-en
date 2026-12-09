/**
 * Rehype plugin: reserve space and set loading hints on content images.
 *
 * Chapter images have no width/height in the source Markdown, so the browser
 * cannot reserve space before the bytes arrive. That produces layout shift
 * (CLS) and delays the LCP image.
 *
 * For every local image, this plugin reads the real pixel dimensions from
 * `public/` via sharp and writes:
 *   width, height          -> reserve intrinsic space (prevents CLS)
 *   decoding="async"       -> do not block rendering while decoding
 *   loading="lazy"         -> defer below-the-fold images
 *
 * The first image on the page is above the fold, so it is loaded eagerly with
 * fetchpriority="high" instead, to become the LCP candidate quickly.
 *
 * Images reach this plugin in two shapes:
 *   - Markdown `![alt](src)` becomes an `element` node.
 *   - Raw HTML `<img ...>` stays a `raw` node, because Astro runs rehype-raw
 *     after user plugins. Those are handled by a string rewrite.
 *
 * A percentage width or height from the source (e.g. width="90%") is kept as
 * CSS so the author's size intent survives, while the attribute carries the
 * real pixel size for space reservation.
 */
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { visit } from 'unist-util-visit';
import sharp from 'sharp';

const cache = new Map();

async function dimensions(file) {
	if (cache.has(file)) return cache.get(file);
	let result = null;
	try {
		const buf = await readFile(file);
		const meta = await sharp(buf).metadata();
		if (meta.width && meta.height) result = { width: meta.width, height: meta.height };
	} catch {
		// File missing or unreadable: leave the image untouched.
		result = null;
	}
	cache.set(file, result);
	return result;
}

/**
 * Read width/height of a remote image. Only a prefix of the response is
 * downloaded (image headers carry dimensions in the first bytes), so this is
 * cheap. Returns null on any failure, timeout, or unparseable format.
 *
 * Remote images are third-party and mostly screenshots, so caching the result
 * for the whole build is enough; nothing here is user input.
 */
async function remoteDimensions(url) {
	if (cache.has(url)) return cache.get(url);
	let result = null;
	try {
		const controller = new AbortController();
		const timer = setTimeout(() => controller.abort(), 5000);
		const res = await fetch(url, { signal: controller.signal });
		clearTimeout(timer);
		if (res.ok && res.body) {
			// Enough bytes for the header of any image format in use.
			const reader = res.body.getReader();
			let bytes = Buffer.alloc(0);
			while (bytes.length < 65536) {
				const { done, value } = await reader.read();
				if (done) break;
				bytes = Buffer.concat([bytes, Buffer.from(value)]);
			}
			reader.cancel().catch(() => {});
			const meta = await sharp(bytes).metadata();
			if (meta.width && meta.height) {
				result = { width: meta.width, height: meta.height };
			} else if (meta.pages && meta.pageHeight && meta.width) {
				result = { width: meta.width, height: meta.pageHeight };
			}
		}
	} catch {
		result = null;
	}
	cache.set(url, result);
	return result;
}

function isPixels(v) {
	return typeof v === 'number' || (typeof v === 'string' && /^\d+$/.test(v));
}

/** Attributes to add for an image, or null when nothing can be resolved. */
async function hintsFor(src, { publicDir, isFirst }) {
	if (typeof src !== 'string' || !src) return null;

	let dim = null;
	if (src.startsWith('//')) return null;
	if (src.startsWith('/')) {
		// The src may be percent-encoded (non-ASCII file names such as
		// /images/general-setting/端口映射.webp). Decode it to match the file
		// on disk. Query strings are ignored.
		let decoded = src.split('?')[0];
		try { decoded = decodeURIComponent(decoded); } catch {}
		dim = await dimensions(path.join(publicDir, decoded));
	} else if (/^https?:\/\//i.test(src)) {
		// Remote image: reserve space too, so a late load does not shift the
		// page. Dimensions come from the remote header.
		dim = await remoteDimensions(src);
	} else {
		return null;
	}
	if (!dim) return null;

	const attrs = { width: dim.width, height: dim.height, decoding: 'async' };
	if (isFirst) {
		attrs.loading = 'eager';
		attrs.fetchpriority = 'high';
	} else {
		attrs.loading = 'lazy';
	}
	return attrs;
}

/** Rewrite attrs of a single raw-HTML <img> tag string. */
function rewriteRawTag(tag, attrs) {
	// Remove any existing width/height/loading/decoding/fetchpriority, keeping
	// a percentage width/height as CSS. Track the author's percentage values.
	let style = '';
	// Capture any explicit numeric pixel width so the author's display size
	// survives. A percentage width moves to CSS instead.
	let pixelWidth = null;
	for (const axis of ['width', 'height']) {
		const pct = tag.match(new RegExp(`\\s${axis}=(["'])(\\d+(?:\\.\\d+)?%)\\1`, 'i'));
		if (pct) {
			style += `${axis}: ${pct[2]};`;
			tag = tag.replace(pct[0], '');
			continue;
		}
		const px = tag.match(new RegExp(`\\s${axis}=(["'])(\\d+)\\1`, 'i'));
		if (px && axis === 'width') pixelWidth = Number(px[2]);
	}
	tag = tag.replace(/\s(?:width|height|loading|decoding|fetchpriority)=("[^"]*"|'[^']*'|\S+)/gi, '');

	if (pixelWidth != null) {
		// Keep the author's pixel width; scale the height to match the ratio.
		const ratio = attrs.height / attrs.width;
		attrs = { ...attrs, width: pixelWidth, height: Math.round(pixelWidth * ratio) };
	}

	if (style) {
		const styleAttr = tag.match(/\sstyle=(["'])(.*?)\1/i);
		if (styleAttr) {
			tag = tag.replace(styleAttr[0], ` style="${style} ${styleAttr[2]}"`);
		} else {
			tag = tag.replace(/\s*\/?>$/, (end) => ` style="${style}"${end}`);
		}
	}

	const added = Object.entries(attrs)
		.map(([k, v]) => ` ${k}="${v}"`)
		.join('');
	return tag.replace(/\s*\/?>$/, (end) => `${added}${end}`);
}

export function rehypeImageOptimize({ publicDir = 'public' } = {}) {
	return async (tree) => {
		// Collect element and raw image nodes in document order, so the first
		// one encountered is the LCP candidate.
		const nodes = [];
		visit(tree, (node) => {
			if (node.type === 'element' && node.tagName === 'img' && typeof node.properties?.src === 'string') {
				nodes.push({ kind: 'element', node });
			} else if (node.type === 'raw' && /<img\b/i.test(node.value)) {
				nodes.push({ kind: 'raw', node });
			}
		});

		let seenLocal = 0;
		for (const { kind, node } of nodes) {
			if (kind === 'element') {
				const attrs = await hintsFor(node.properties.src, { publicDir, isFirst: seenLocal === 0 });
				if (!attrs) continue;

				// Percentage width/height moves to CSS; the attribute carries
				// the real pixel size.
				for (const axis of ['width', 'height']) {
					const val = node.properties[axis];
					if (typeof val === 'string' && /^\d+(\.\d+)?%$/.test(val)) {
						node.properties.style = `${axis}: ${val};${node.properties.style ? ' ' + node.properties.style : ''}`;
					}
				}
				for (const [k, v] of Object.entries(attrs)) {
					const keep = (k === 'width' || k === 'height') && isPixels(node.properties[k]);
					if (!keep) node.properties[k] = v;
				}
				seenLocal++;
				continue;
			}

			// Raw node: may contain several <img> tags. Rewrite each in order.
			// Rebuild the string by walking tag positions, so identical tags
			// cannot map to the wrong replacement.
			const tagRe = /<img\b[^>]*>/gi;
			let out = '';
			let last = 0;
			for (const m of node.value.matchAll(tagRe)) {
				out += node.value.slice(last, m.index);
				const tag = m[0];
				const srcMatch = tag.match(/\ssrc=(["'])(.*?)\1/i);
				let replacement = tag;
				if (srcMatch) {
					const attrs = await hintsFor(srcMatch[2], { publicDir, isFirst: seenLocal === 0 });
					if (attrs) {
						replacement = rewriteRawTag(tag, attrs);
						seenLocal++;
					}
				}
				out += replacement;
				last = m.index + tag.length;
			}
			out += node.value.slice(last);
			node.value = out;
		}
	};
}
