# HybridSearch

Ask a question and get the paragraph, and the sentence, that answers it. HybridSearch searches two ways, by keywords and by
meaning, and a learned reranker combines them. The meaning vectors live in an HNSW vector index written from scratch.
Everything, including the vector index, runs in the browser (`web/`).

This is the retrieval half of a RAG system, built piece by piece and measured honestly.

**Live demo:** https://abdul-hasyb.github.io/ai-portfolio/hybrid-search/

**How it was built, step by step:** [docs/HOW-IT-WAS-BUILT.md](docs/HOW-IT-WAS-BUILT.md)

## How well it works

SQuAD v1.1 as a search test: 10,570 questions from SQuAD's 48 test articles, each searched among all 20,963 paragraphs of
SQuAD. A hit means the paragraph the question was written about.

| Method | Right paragraph first | In the top 5 | In the top 20 |
|---|---|---|---|
| Keywords (BM25) | 72.5% | 88.4% | 94.2% |
| Meaning (encoder trained from scratch) | 26.2% | 40.1% | 52.9% |
| Both lists merged (reciprocal rank fusion) | 49.4% | 76.8% | 92.0% |
| **Both, then the learned reranker** | **73.9%** | **89.2%** | **94.7%** |
| The reranker without the meaning clues | 73.6% | 89.2% | 94.7% |

What this shows:

- **Keyword search is hard to beat on SQuAD.** People wrote the questions while reading the paragraph, so they share
  many words with it.
- **A small encoder trained from scratch is weak on its own.** With no pretraining and 79,066 training questions, it
  finds the right paragraph first about a quarter of the time.
- **Merging the two lists as equals makes things worse** (72.5% to 49.4% first), because the weaker list pushes good
  results down.
- **A learned reranker is the right way to combine them.** It weighs 12 clues per candidate and gains 1.4 points over
  keywords alone. Most of that gain comes from the keyword clues it adds (matching word pairs, the best single
  sentence, the title); the meaning clues add 0.3 points.

### Keeping the test fair

- The test questions come from SQuAD's dev set, whose 48 articles are not in SQuAD's training set.
- Every 10th training article (44 articles, 8,533 questions) was held out as a tune set. The encoder never trained on
  it. The reranker learned on it, and its form (logistic regression or a small network) was picked by 5-fold
  cross-validation on it.
- The test questions were scored once.

## The vector index

Finding the 10 sentence vectors closest to 1,000 test questions among all 103,344, in plain JavaScript on one processor
core (Node). Recall is the share of the true 10 nearest that the index finds; checking every vector takes 21.7 ms per question.

| Graph | ef | Recall, question queries | Recall, sentence queries | Time per question | Vectors checked |
|---|---|---|---|---|---|
| M 16, built with ef 100 (138 s) | 10 | 44.1% | 89.4% | 0.28 ms | 391 |
| M 16, built with ef 100 (138 s) | 20 | 56.5% | 93.3% | 0.43 ms | 590 |
| M 16, built with ef 100 (138 s) | 40 | 67.7% | 95.3% | 0.69 ms | 938 |
| M 16, built with ef 100 (138 s) | 80 | 78.3% | 96.7% | 1.22 ms | 1,568 |
| M 16, built with ef 100 (138 s) | 160 | 88.1% | 98.0% | 2.27 ms | 2,818 |
| M 32, built with ef 200 (494 s) | 10 | 56.3% | 97.3% | 0.39 ms | 633 |
| M 32, built with ef 200 (494 s) | 20 | 68.6% | 98.4% | 0.60 ms | 971 |
| M 32, built with ef 200 (494 s) | 40 | 80.1% | 99.0% | 1.02 ms | 1,580 |
| M 32, built with ef 200 (494 s) | 80 | 89.6% | 99.5% | 1.79 ms | 2,742 |
| M 32, built with ef 200 (494 s) | 160 | 95.8% | 99.7% | 3.29 ms | 4,994 |

Questions are harder for the index than sentences: a question's nearest sentences are farther away (mean distance
0.48, against 0.35 between sentences), and graph indexes find out-of-distribution queries harder to navigate. A
denser graph (M 32) closes most of the gap. The web page uses M 32 over its 10,418 sentences.

## How it works

1. **Keywords.** BM25 (k1 = 0.9, b = 0.4) over each paragraph and its article title, without very common words.
2. **Meaning.** Every paragraph is split into sentences (103,344 in all), each read with its article title. An encoder
   turns each sentence and each question into 128 numbers of length 1: word vectors plus hashed letter triples, one
   convolution (width 3, 256 channels), attention pooling and a projection, 3.4 million weights in all. It was trained
   from scratch with a contrastive loss: a question must pick the sentence holding its answer out of 512 candidates,
   including a hard one for each question (another sentence of the same paragraph, or the closest sentence of a
   paragraph keyword search confuses with it). A paragraph's meaning score is the score of its best sentence.
3. **Both, then rerank.** The keyword and meaning top-50 lists are merged. For each candidate, 12 clues: both scores
   (raw and relative to the best), both ranks, the share of question words found (weighted by rarity), the share of
   question word pairs found, the best single sentence's share, title words in the question, and two answer-type checks
   (a "when" question and a year in the text; "how many" and a number). A small network (16 hidden units) turns them
   into the final order.
4. **The vector index.** HNSW (Malkov and Yashunin): sentences sit on layered graphs, a search hops greedily on the sparse
   top layers and widens on the bottom one. Written from scratch in `web/hnsw.js`, used both by the benchmark and the
   page.

## Run it

```
pip install -r requirements.txt
python get_data.py          # SQuAD v1.1, about 35 MB
python train_dense.py       # about 40 minutes on one processor core
python evaluate.py          # every method on the test questions, and learns the reranker
python ablation.py          # the reranker without the meaning clues
python export_web.py        # files for the web page, and the page's index
node bench_index.mjs        # the vector index benchmark
python -m pytest tests
python -m http.server -d web   # then open http://localhost:8000
```

The trained encoder (`encoder.pt`) and all scores (`results/`) are included.

## Limits

- The encoder is small and has no pretraining, so it only helps a little. A pretrained sentence encoder would change
  that picture; this project shows what a model trained from scratch can and can't do.
- SQuAD favours keyword search. Questions written in different words from the text would favour meaning search more.
- The sentence splitter is a simple rule, so abbreviations like "U.S." can split a sentence early.
- The web page searches only the 2,067 test paragraphs, so the page's results are easier than the measured test.

## Data and credits

[SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., 2016), CC BY-SA 4.0, from Wikipedia.
`get_data.py` copies it from the SQuAD-explorer repository on GitHub.

Built with help from Claude.
