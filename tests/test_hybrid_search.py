"""Run with: python -m pytest tests"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from hybrid_search.data import BM25, recall, sentences, terms, top
from hybrid_search.dense import Encoder, tokens
from hybrid_search.rerank import Paragraph, clues

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["The Rhine flows from the Swiss Alps to the North Sea.", "Oxygen is a chemical element with symbol O.",
        "Nikola Tesla was born in 1856 in Smiljan."]


def test_keyword_search_finds_the_obvious_paragraph():
    bm = BM25(DOCS)
    assert top(bm.scores(["When was Tesla born?", "Where does the Rhine flow?"]), 1)[:, 0].tolist() == [2, 0]
    assert "the" not in terms("the Rhine")


def test_sentences_split_where_a_new_one_starts():
    text = "Tesla was born in 1856. He moved to America. It was 3.5 km away."
    assert [text[a:b] for a, b in sentences(text)] == ["Tesla was born in 1856.", "He moved to America.", "It was 3.5 km away."]


def test_recall_counts_ranks():
    ranked = np.array([[3, 1, 2], [0, 2, 1], [2, 0, 1]])
    r = recall(ranked, [1, 0, 1], ks=(1, 2))
    assert r["R@1"] == round(1 / 3, 4) and r["R@2"] == round(2 / 3, 4)


def test_clues_prefer_the_matching_paragraph():
    paras = [Paragraph("Nikola Tesla", DOCS[2]), Paragraph("Oxygen", DOCS[1])]
    rows = clues("When was Nikola Tesla born?", {"nikola": 3.0, "tesla": 3.0, "born": 1.0}, [(paras[0], 5.0, 0.6, 0, 0), (paras[1], 0.0, 0.1, 50, 1)])
    assert rows.shape == (2, 12) and (rows[0] > rows[1])[[0, 2, 6, 8, 9, 10]].all()


def test_encoder_gives_unit_vectors():
    torch.manual_seed(0)
    model = Encoder(vocab=40)
    ids, g = tokens(DOCS, {"rhine": 2, "tesla": 3}, 16)
    v = model.embed(ids, g, 1)
    assert v.shape == (3, 128) and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_hnsw_finds_nearly_all_true_neighbours():
    script = """const fs=require('fs');(0,eval)(fs.readFileSync('web/hnsw.js','utf8'));const dim=32,n=3000,data=new Float32Array(n*dim);let s=7;
const r=()=>{s=(s*16807)%2147483647;return s/2147483647-.5};
for(let i=0;i<n;i++){let z=0;for(let k=0;k<dim;k++){const v=r();data[i*dim+k]=v;z+=v*v}z=Math.sqrt(z);for(let k=0;k<dim;k++)data[i*dim+k]/=z}
const h=new HNSW(dim,{M:12,efConstruction:80});for(let i=0;i<n;i++)h.add(data.subarray(i*dim,(i+1)*dim));let hit=0;
for(let q=0;q<100;q++){const v=data.subarray(q*dim,(q+1)*dim),t=exactSearch(data,dim,n,v,10).map(x=>x[1]),g=new Set(h.search(v,10,60).map(x=>x[1]));hit+=t.filter(x=>g.has(x)).length}
console.log(hit/1000)"""
    out = subprocess.run(["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert float(out) > 0.95


@pytest.mark.skipif(not shutil.which("node") or not (ROOT / "web/encoder.json").exists() or not (ROOT / "encoder.pt").exists(),
                    reason="needs node, encoder.pt and python export_web.py")
def test_web_encoder_agrees_with_pytorch():
    saved = torch.load(ROOT / "encoder.pt", weights_only=False)
    model = Encoder(**saved["config"])
    model.load_state_dict(saved["weights"])
    qs = ["When was Nikola Tesla born?", "What is the largest rainforest?", "Which river flows into the North Sea?"]
    want = model.embed(*tokens(qs, saved["vocab"], 40), 0)
    script = """const fs=require('fs');(0,eval)(fs.readFileSync('web/hybrid-search.js','utf8'));const m=JSON.parse(fs.readFileSync('web/encoder.json')),b=Buffer.from(m.blob,'base64');
const e=new HybridSearchEncoder(m,b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(q=>Array.from(e.embed(q)))))"""
    got = np.array(json.loads(subprocess.run(["node", "-e", script], input=json.dumps(qs), cwd=ROOT, capture_output=True, text=True, check=True).stdout))
    assert (np.sum(got * want, 1) > 0.995).all()  # one byte per weight in the browser: nearly the same direction
