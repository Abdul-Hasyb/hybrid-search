// HybridSearch in the browser: keyword search (BM25), the meaning encoder, the HNSW vector index and the reranker,
// the same as the Python version.
(function (root) {
  const STOP = new Set(`a an the of in on at to for from by with and or is are was were be been being what which who whom whose when where why
how did does do that this these those as it its his her their there than then into over under after before during while has have
had not no if also such can could would should may might will about`.split(/\s+/));
  const words = t => t.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
  const terms = t => words(t).filter(w => !STOP.has(w));
  const GRAMS = 16384, PER_WORD = 8, Q_LEN = 40, DEPTH = 50;
  function grams(word) { // up to 8 hashed letter triples (FNV-1a)
    const w = Array.from('<' + word + '>'), out = [];
    for (let i = 0; i < Math.max(1, w.length - 2); i++) {
      let h = 2166136261;
      for (const ch of w.slice(i, i + 3)) h = Math.imul(h ^ ch.codePointAt(0), 16777619) >>> 0;
      out.push(1 + h % (GRAMS - 1));
    }
    return out.slice(0, PER_WORD);
  }

  class Encoder { // words + letter triples -> one convolution -> attention pooling -> 128 numbers of length 1
    constructor(meta, buf) {
      this.c = meta.config; this.vocab = new Map(meta.words.map((w, i) => [w, meta.ids[i]])); this.w = {};
      const dv = new DataView(buf);
      for (const t of meta.tensors) { // int8 rows, then one float32 scale per row
        const q = new Int8Array(buf, t.at, t.rows * t.cols), out = new Float32Array(t.rows * t.cols);
        for (let r = 0; r < t.rows; r++) { const s = dv.getFloat32(t.scales + 4 * r, true); for (let k = 0; k < t.cols; k++) out[r * t.cols + k] = q[r * t.cols + k] * s }
        this.w[t.name] = out; if (t.map) this.w[t.name + '.rows'] = new Map(t.map.map((id, r) => [id, r]));
      }
    }
    row(name, id) { const r = this.w[name + '.rows'] ? this.w[name + '.rows'].get(id) : id, d = this.c.d; return r === undefined ? null : this.w[name].subarray(r * d, r * d + d) }
    embed(text) {
      const { d, hidden, out } = this.c, ws = words(text).slice(0, Q_LEN), L = ws.length, kind = this.row('kind.weight', 0);
      if (!L) return null;
      const x = ws.map(w => {
        const v = new Float32Array(d), id = this.vocab.get(w) ?? 1, e = id > 1 ? this.row('word.weight', id) : null, g = grams(w).map(h => this.row('gram.weight', h)).filter(Boolean);
        for (let k = 0; k < d; k++) v[k] = (e ? e[k] : 0) + kind[k];
        for (const r of g) for (let k = 0; k < d; k++) v[k] += r[k] / grams(w).length;
        return v;
      });
      const pad = L < Q_LEN ? kind : null, W = this.w['conv.weight'], B = this.w['conv.bias'], h = [];
      for (let t = 0; t < L; t++) { // Conv1d(kernel 3), then GELU
        const y = new Float32Array(hidden), nb = [t > 0 ? x[t - 1] : null, x[t], t + 1 < L ? x[t + 1] : pad];
        for (let o = 0; o < hidden; o++) {
          let s = B[o];
          for (let k = 0; k < 3; k++) { const v = nb[k]; if (!v) continue; for (let i = 0, base = o * d * 3 + k; i < d; i++) s += W[base + 3 * i] * v[i] }
          y[o] = 0.5 * s * (1 + Math.tanh(0.7978845608028654 * (s + 0.044715 * s * s * s)));
        }
        h.push(y);
      }
      const sw = this.w['score.weight'], sb = this.w['score.bias'][0], sc = h.map(v => { let s = sb; for (let i = 0; i < hidden; i++) s += sw[i] * v[i]; return s });
      const top = Math.max(...sc), e = sc.map(s => Math.exp(s - top)), z = e.reduce((a, b) => a + b, 0), pooled = new Float32Array(hidden);
      h.forEach((v, t) => { for (let i = 0; i < hidden; i++) pooled[i] += e[t] / z * v[i] });
      const P = this.w['proj.weight'], pb = this.w['proj.bias'], vec = new Float32Array(out); let n = 0;
      for (let o = 0; o < out; o++) { let s = pb[o]; for (let i = 0; i < hidden; i++) s += P[o * hidden + i] * pooled[i]; vec[o] = s; n += s * s }
      n = Math.sqrt(n); for (let o = 0; o < out; o++) vec[o] /= n;
      return vec;
    }
  }

  class BM25 {
    constructor(docs, k1 = 0.9, b = 0.4) {
      this.post = new Map(); const lens = docs.map(d => { const c = new Map(); for (const t of terms(d)) c.set(t, (c.get(t) || 0) + 1); this.tf = this.tf || []; this.tf.push(c); return [...c.values()].reduce((a, x) => a + x, 0) });
      const avg = lens.reduce((a, x) => a + x, 0) / docs.length; this.idf = new Map();
      this.tf.forEach(c => { for (const t of c.keys()) this.idf.set(t, (this.idf.get(t) || 0) + 1) });
      for (const [t, df] of this.idf) this.idf.set(t, Math.log(1 + (docs.length - df + 0.5) / (df + 0.5)));
      this.tf.forEach((c, i) => { for (const [t, n] of c) { if (!this.post.has(t)) this.post.set(t, []); this.post.get(t).push([i, this.idf.get(t) * n * (k1 + 1) / (n + k1 * (1 - b + b * lens[i] / avg))]) } });
      this.n = docs.length; delete this.tf;
    }
    scores(q) { const s = new Float32Array(this.n); for (const t of new Set(terms(q))) for (const [i, w] of this.post.get(t) || []) s[i] += w; return s }
  }

  const SENTENCE = /(?<=[.!?])\s+/, YEAR = /\b\d{3,4}\b/, DIGIT = /\d/;
  class Paragraph {
    constructor(title, text) {
      const ws = words(text); this.terms = new Set(ws.filter(w => !STOP.has(w))); this.pairs = new Set(ws.slice(1).map((w, i) => ws[i] + ' ' + w));
      this.sentences = text.split(SENTENCE).map(s => new Set(words(s).filter(w => !STOP.has(w))));
      this.title = new Set(words(title).filter(w => !STOP.has(w))); this.year = YEAR.test(text); this.digit = DIGIT.test(text);
    }
  }
  function clues(question, idf, cands) { // [paragraph, keyword score, meaning score, keyword rank, meaning rank] -> one row each
    const ws = words(question), qt = [...new Set(ws.filter(w => !STOP.has(w)))], weight = new Map(qt.map(w => [w, idf.get(w) || 0]));
    const total = [...weight.values()].reduce((a, x) => a + x, 0) || 1, qpairs = new Set(ws.slice(1).map((w, i) => ws[i] + ' ' + w)), qset = new Set(qt), low = question.toLowerCase();
    const when = low.startsWith('when') || low.includes('what year') || low.includes('which year'), many = low.includes('how many') || low.includes('how much');
    const topK = Math.max(...cands.map(c => c[1])) || 1, topM = Math.max(...cands.map(c => c[2]));
    return cands.map(([p, k, m, kr, mr]) => {
      let found = 0; for (const w of qt) if (p.terms.has(w)) found += weight.get(w); found /= total;
      let best = 0; for (const s of p.sentences) { let v = 0; for (const w of qt) if (s.has(w)) v += weight.get(w); best = Math.max(best, v / total) }
      let pairs = 0; for (const x of qpairs) if (p.pairs.has(x)) pairs++;
      let title = 0; for (const w of p.title) if (qset.has(w)) title++;
      return [k / topK, k / total, m, m - topM, 1 / (1 + kr), 1 / (1 + mr), found, pairs / Math.max(1, qpairs.size), best, title / Math.max(1, p.title.size), +(when && p.year), +(many && p.digit)];
    });
  }
  function rerank(model, rows) {
    return rows.map(x => { let h = x.map((v, i) => (v - model.mean[i]) / model.std[i]); model.layers.forEach(([W, b], l) => { h = b.map((bj, j) => h.reduce((s, v, i) => s + v * W[i][j], bj)); if (l < model.layers.length - 1) h = h.map(Math.tanh) }); return h[0] });
  }
  const topN = (scores, n) => Array.from(scores.keys()).filter(i => scores[i] > -Infinity).sort((a, b) => scores[b] - scores[a]).slice(0, n);
  function fuse(a, b, k = 60) { const s = new Map(); for (const l of [a, b]) l.forEach((p, r) => s.set(p, (s.get(p) || 0) + 1 / (k + r + 1))); return [...s.keys()].sort((x, y) => s.get(y) - s.get(x)) }

  Object.assign(root, { HybridSearchEncoder: Encoder, HybridSearchBM25: BM25, HybridSearchParagraph: Paragraph, hybridSearchClues: clues, hybridSearchRerank: rerank, hybridSearchTop: topN, hybridSearchFuse: fuse, hybridSearchWords: words, HYBRID_SEARCH_STOP: STOP, HYBRID_SEARCH_DEPTH: DEPTH });
})(typeof window == 'undefined' ? globalThis : window);
