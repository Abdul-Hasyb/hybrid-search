// Build the web page's HNSW index over the library's sentence vectors (the same numbers the page loads), and save the
// graph compactly (base64 in index.json): for each sentence, its top layer, then for each layer the number of links and the linked sentences.
import fs from 'fs';
(0, eval)(fs.readFileSync(new URL('./web/hnsw.js', import.meta.url), 'utf8'));
const dim = 128, V = new Float32Array(fs.readFileSync(new URL('./data/web_vectors.f32', import.meta.url)).buffer.slice(0)), n = V.length / dim;
const index = new HNSW(dim, { M: 32, efConstruction: 200, seed: 1 });
const t = performance.now();
for (let i = 0; i < n; i++) index.add(V.subarray(i * dim, (i + 1) * dim));
const out = [];
for (const levels of index.links) { out.push(levels.length - 1); for (const l of levels) out.push(l.length, ...l) }
fs.writeFileSync(new URL('./web/index.json', import.meta.url), JSON.stringify({ count: n, entry: index.entry, top: index.top, M: 32, efConstruction: 200, build_seconds: +((performance.now() - t) / 1000).toFixed(2), links: Buffer.from(new Uint16Array(out).buffer).toString('base64') }));
console.log(`index of ${n} sentences built in ${((performance.now() - t) / 1000).toFixed(1)} s`);
