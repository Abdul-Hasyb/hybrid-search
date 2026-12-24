// Benchmark the HNSW index against checking every vector: build time, recall of the true 10 nearest, time per query.
// Two graph settings, and two kinds of query: questions (what search uses) and sentences from the index itself.
// node bench_index.mjs  (needs data/sentences.f32, data/web_vectors.f32, data/questions.f32 and data/question_parts.json)
import fs from 'fs';
(0, eval)(fs.readFileSync(new URL('./web/hnsw.js', import.meta.url), 'utf8'));
const dim = 128, load = f => new Float32Array(fs.readFileSync(new URL(f, import.meta.url)).buffer.slice(0));
const S = load('./data/sentences.f32'), W = load('./data/web_vectors.f32'), Q = load('./data/questions.f32'), parts = JSON.parse(fs.readFileSync(new URL('./data/question_parts.json', import.meta.url)));
const test = parts.map((p, i) => p == 'test' ? i : -1).filter(i => i >= 0).filter((_, n) => n % 10 == 0).slice(0, 1000);
const runs = [];
for (const [name, data] of [["the web page's sentences (48 articles)", W], ['every sentence (490 articles)', S]]) {
  const n = data.length / dim, kinds = { questions: test.map(q => Q.subarray(q * dim, (q + 1) * dim)), sentences: [...Array(1000).keys()].map(i => { const j = Math.floor(i * n / 1000); return data.subarray(j * dim, (j + 1) * dim) }) };
  const truth = {}, exactMs = {};
  for (const [k, qs] of Object.entries(kinds)) { const t = performance.now(); truth[k] = qs.map(v => exactSearch(data, dim, n, v, 10).map(x => x[1])); exactMs[k] = (performance.now() - t) / qs.length }
  for (const [M, efC] of [[16, 100], [32, 200]]) {
    const index = new HNSW(dim, { M, efConstruction: efC, seed: 1 });
    let t = performance.now();
    for (let i = 0; i < n; i++) index.add(data.subarray(i * dim, (i + 1) * dim));
    const row = { vectors: n, name, M, efConstruction: efC, build_seconds: +((performance.now() - t) / 1000).toFixed(1), exact_ms: +exactMs.questions.toFixed(3), queries: {} };
    for (const [k, qs] of Object.entries(kinds)) {
      row.queries[k] = [];
      for (const ef of [10, 20, 40, 80, 160]) {
        let hit = 0; index.checks = 0; t = performance.now();
        qs.forEach((v, j) => { const got = new Set(index.search(v, 10, ef).map(x => x[1])); hit += truth[k][j].filter(x => got.has(x)).length });
        row.queries[k].push({ ef, recall_at_10: +(hit / (10 * qs.length)).toFixed(4), ms: +((performance.now() - t) / qs.length).toFixed(3), vectors_checked: Math.round(index.checks / qs.length) });
      }
    }
    runs.push(row); console.log(JSON.stringify(row));
  }
}
fs.writeFileSync(new URL('./results/vector_index.json', import.meta.url), JSON.stringify({ queries: test.length, runs }, null, 1));
