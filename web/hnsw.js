// A vector index from scratch: HNSW (Malkov and Yashunin, 2016). Vectors live on layered graphs; a search starts on
// the sparse top layer, walks greedily towards the query, and drops down a layer each time it can get no closer.
// Vectors must be unit length: distance is 1 - dot product.
(function (root) {
  class Heap { // binary heap of [distance, id]; max = true keeps the largest on top
    constructor(max) { this.a = []; this.max = max }
    get size() { return this.a.length }
    top() { return this.a[0] }
    less(i, j) { return this.max ? this.a[i][0] > this.a[j][0] : this.a[i][0] < this.a[j][0] }
    push(x) {
      const a = this.a; a.push(x); let i = a.length - 1;
      while (i > 0) { const p = (i - 1) >> 1; if (!this.less(i, p)) break;[a[i], a[p]] = [a[p], a[i]]; i = p }
    }
    pop() {
      const a = this.a, out = a[0], last = a.pop();
      if (a.length) {
        a[0] = last; let i = 0;
        for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < a.length && this.less(l, m)) m = l; if (r < a.length && this.less(r, m)) m = r; if (m == i) break;[a[i], a[m]] = [a[m], a[i]]; i = m }
      }
      return out;
    }
  }
  const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 };

  class HNSW {
    constructor(dim, { M = 16, efConstruction = 100, seed = 1 } = {}) {
      Object.assign(this, { dim, M, M0: 2 * M, efC: efConstruction, mL: 1 / Math.log(M), rand: random(seed) });
      this.data = new Float32Array(1024 * dim); this.count = 0; this.links = []; this.entry = -1; this.top = -1;
      this.seen = new Uint32Array(1024); this.stamp = 0; this.checks = 0;
    }
    vec(i) { return this.data.subarray(i * this.dim, (i + 1) * this.dim) }
    dist(q, i) { this.checks++; const d = this.dim, o = i * d, v = this.data; let s = 0; for (let k = 0; k < d; k++) s += q[k] * v[o + k]; return 1 - s }
    grow() {
      const d = new Float32Array(this.data.length * 2); d.set(this.data); this.data = d;
      const s = new Uint32Array(this.seen.length * 2); s.set(this.seen); this.seen = s;
    }
    layer(q, entries, ef, level, trace) { // best-first search on one layer; returns up to ef nearest as [distance, id]
      const stamp = ++this.stamp, near = new Heap(false), best = new Heap(true);
      for (const [d, id] of entries) { this.seen[id] = stamp; near.push([d, id]); best.push([d, id]) }
      while (near.size) {
        const [d, id] = near.pop();
        if (best.size >= ef && d > best.top()[0]) break;
        for (const nb of this.links[id][level]) {
          if (this.seen[nb] == stamp) continue;
          this.seen[nb] = stamp;
          const dn = this.dist(q, nb);
          if (trace) trace.push([level, id, nb]);
          if (best.size < ef || dn < best.top()[0]) { near.push([dn, nb]); best.push([dn, nb]); if (best.size > ef) best.pop() }
        }
      }
      return best.a.sort((x, y) => x[0] - y[0]);
    }
    choose(cands, m) { // keep a neighbour only if it is closer to the new point than to any neighbour already kept
      const out = [];
      for (const [d, id] of cands) {
        if (out.length >= m) break;
        const v = this.vec(id);
        if (out.every(([, o]) => this.dist(v, o) > d)) out.push([d, id]);
      }
      for (const c of cands) { if (out.length >= m) break; if (!out.includes(c)) out.push(c) }
      return out;
    }
    add(vector) {
      if (this.count * this.dim >= this.data.length) this.grow();
      const id = this.count++, level = Math.floor(-Math.log(1 - this.rand()) * this.mL);
      this.data.set(vector, id * this.dim);
      this.links.push(Array.from({ length: level + 1 }, () => []));
      if (this.entry < 0) { this.entry = id; this.top = level; return id }
      const q = this.vec(id);
      let ep = [[this.dist(q, this.entry), this.entry]];
      for (let l = this.top; l > level; l--) ep = this.layer(q, ep, 1, l);
      for (let l = Math.min(level, this.top); l >= 0; l--) {
        const cands = this.layer(q, ep, this.efC, l), max = l ? this.M : this.M0;
        const keep = this.choose(cands, this.M);
        this.links[id][l] = keep.map(c => c[1]);
        for (const [, nb] of keep) { // link back, and prune the neighbour's list if it is now too long
          const list = this.links[nb][l]; list.push(id);
          if (list.length > max) { const v = this.vec(nb); this.links[nb][l] = this.choose(list.map(o => [this.dist(v, o), o]).sort((x, y) => x[0] - y[0]), max).map(c => c[1]) }
        }
        ep = cands;
      }
      if (level > this.top) { this.top = level; this.entry = id }
      return id;
    }
    search(q, k = 10, ef = 50, trace = null) { // -> [[distance, id]] nearest first; trace collects [layer, from, to] steps
      if (this.entry < 0) return [];
      let ep = [[this.dist(q, this.entry), this.entry]];
      for (let l = this.top; l > 0; l--) { const next = this.layer(q, ep, 1, l, trace); ep = next }
      return this.layer(q, ep, Math.max(ef, k), 0, trace).slice(0, k);
    }
  }
  function exact(data, dim, count, q, k) { // check every vector: the slow, always-right answer
    const best = new Heap(true);
    for (let i = 0; i < count; i++) {
      let s = 0; const o = i * dim; for (let j = 0; j < dim; j++) s += q[j] * data[o + j];
      const d = 1 - s; if (best.size < k) best.push([d, i]); else if (d < best.top()[0]) { best.pop(); best.push([d, i]) }
    }
    return best.a.sort((x, y) => x[0] - y[0]);
  }
  Object.assign(root, { HNSW, exactSearch: exact });
})(typeof window == 'undefined' ? globalThis : window);
