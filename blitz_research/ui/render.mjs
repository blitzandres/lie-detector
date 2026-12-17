// Render the analysis view frame by frame in headless Chrome and pipe JPEGs to ffmpeg.
// usage: node render.mjs RUN_DIR OUT_VIDEO_OR_DIR [--fps 30] [--stills k1,k2,...]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer';

const here = path.dirname(fileURLToPath(import.meta.url));
const [runDir, outPath, ...rest] = process.argv.slice(2);
const opt = (name, dflt) => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : dflt; };
const fps = Number(opt('--fps', '30'));
const stills = opt('--stills', null);
const tweakpane = path.join(here, 'node_modules', 'tweakpane', 'dist', 'tweakpane.min.js');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
  '.png': 'image/png', '.jpg': 'image/jpeg', '.f32': 'application/octet-stream' };

function resolve(url) {
  const p = decodeURIComponent(url.split('?')[0]);
  if (p === '/' ) return path.join(here, 'index.html');
  if (p === '/vendor/tweakpane.min.js') return tweakpane;
  if (p.startsWith('/run/')) return path.join(runDir, path.normalize(p.slice(5)).replace(/^(\.\.[/\\])+/, ''));
  return path.join(here, path.normalize(p).replace(/^(\.\.[/\\])+/, ''));
}
const server = http.createServer((req, res) => {
  const f = resolve(req.url);
  fs.readFile(f, (err, data) => {
    if (err) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { 'Content-Type': types[path.extname(f)] || 'application/octet-stream' }); res.end(data);
  });
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}/`;

const browser = await puppeteer.launch({ headless: 'shell', args: ['--no-sandbox', '--force-device-scale-factor=1'] });
const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
page.on('pageerror', e => console.error('page error:', e.message));
await page.goto(base, { waitUntil: 'load' });
await page.waitForFunction('window.ready || window.loadError', { timeout: 60000 });
const err = await page.evaluate('window.loadError');
if (err) throw new Error(err);

const outDur = await page.evaluate('window.outDuration()');
const total = Math.ceil(outDur * fps);
const printed = new Set();
const take = async k => {
  await page.evaluate('window.clearPrinted()');
  await page.evaluate((k, f) => window.renderFrame(k, f), k, fps);
  for (const v of await page.evaluate('window.printedNumbers()')) printed.add(JSON.stringify(v));
  return page.screenshot({ type: 'jpeg', quality: 92 });
};

if (stills) {
  fs.mkdirSync(outPath, { recursive: true });
  for (const k of stills.split(',').map(Number)) {
    fs.writeFileSync(path.join(outPath, `frame_${String(k).padStart(6, '0')}.jpg`), await take(k));
  }
} else {
  const ff = spawn('ffmpeg', ['-y', '-v', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'mjpeg',
    '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'veryfast', outPath],
    { stdio: ['pipe', 'inherit', 'inherit'] });
  for (let k = 0; k < total; k++) {
    const buf = await take(k);
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
    if (k % 150 === 0) console.error(`frame ${k}/${total}`);
  }
  ff.stdin.end();
  await new Promise((r, j) => ff.on('close', c => (c === 0 ? r() : j(new Error('ffmpeg ' + c)))));
}
fs.writeFileSync(path.join(runDir, stills ? 'printed_stills.json' : 'printed.json'),
  JSON.stringify({ frames: stills ? stills.split(',').length : total, fps, values: [...printed].map(s => JSON.parse(s)) }));
await browser.close();
server.close();
console.log(JSON.stringify({ frames: stills ? stills : total, out: outPath, distinct_numbers: printed.size }));
