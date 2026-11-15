// Turns the demo build (dist-demo/) into one self-contained HTML file: the stylesheet and the
// JavaScript bundle are inlined so the preview can be opened or hosted as a single page.
// Usage: node scripts/inline-demo.mjs [output.html]
import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const dist = join(root, 'dist-demo')
const out = resolve(process.argv[2] || join(dist, 'study-buddy-preview.html'))
const html = readFileSync(join(dist, 'index.html'), 'utf8')

const asset = (href) => readFileSync(join(dist, href.replace(/^\//, '')), 'utf8')
const cssHref = html.match(/<link rel="stylesheet"[^>]*href="([^"]+)"/)?.[1]
const jsSrc = html.match(/<script type="module"[^>]*src="([^"]+)"/)?.[1]
if (!cssHref || !jsSrc) throw new Error('Could not find the built CSS/JS in dist-demo/index.html')

// A literal "</script" inside the bundle would end the inline script early. Libraries such as
// the Markdown parser contain the U+FFFD replacement character on purpose; write it as an
// escape so the file stays plain text (it only ever appears inside JS strings and regexes).
const js = asset(jsSrc).replace(/<\/script/gi, '<\\/script').replace(/�/g, '\\uFFFD')
const css = asset(cssHref)
const fonts = html.match(/<link[^>]+fonts\.googleapis\.com\/css2[^>]*>/)?.[0] ?? ''

const page = `<title>Study Buddy</title>
<meta name="description" content="Study Buddy: an AI study companion for Nigerian students from Primary to Tertiary.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
${fonts}
<style>
${css}
</style>
<div id="root"></div>
<script type="module">
${js}
</script>
`
writeFileSync(out, page)
console.log(`Wrote ${out} (${(page.length / 1024).toFixed(0)} KB)`)
