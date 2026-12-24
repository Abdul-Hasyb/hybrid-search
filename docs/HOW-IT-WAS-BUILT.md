# HybridSearch — How It Was Built

> 🔎 The full story of HybridSearch: what it does, how keyword search, meaning search and the reranker fit together, how the vector index works, how it was tested, and the problems we hit. Built by Abdul Haseeb · [github.com/Abdul-Hasyb](https://github.com/Abdul-Hasyb)

**Contents**

- [What HybridSearch is](#what-hybridsearch-is)
- [How well it works](#how-well-it-works)
- [Tech stack](#tech-stack)
- [Big picture: how the parts connect](#big-picture-how-the-parts-connect)
- [Project tree](#project-tree)
- [How it works, step by step](#how-it-works-step-by-step)
- [Keeping the test fair](#keeping-the-test-fair)
- [Problems we hit & how we fixed them](#problems-we-hit--how-we-fixed-them)
- [What I learned](#what-i-learned)
- [Running it](#running-it)
- [Limits](#limits)
- [What's next](#whats-next)

## What HybridSearch is

Ask a question and get the paragraph, and the sentence, that answers it. HybridSearch searches two ways, by keywords and by meaning, and a learned reranker combines them. The meaning vectors live in an HNSW vector index written from scratch. Everything, the vector index included, runs in the browser.

It is the retrieval half of a RAG system (the part that finds the right text before a language model answers), built piece by piece and measured honestly.

## How well it works

SQuAD v1.1 used as a search test: 10,570 questions from SQuAD's 48 test articles, each searched among all 20,963 paragraphs of SQuAD. A hit means the paragraph the question was written about.

| Method | Right paragraph first | In the top 5 | In the top 20 |
| --- | --- | --- | --- |
| Keywords (BM25) | 72.5% | 88.4% | 94.2% |
| Meaning (encoder trained from scratch) | 26.2% | 40.1% | 52.9% |
| Both lists merged (reciprocal rank fusion) | 49.4% | 76.8% | 92.0% |
| **Both, then the learned reranker** | **73.9%** | **89.2%** | **94.7%** |
| The reranker without the meaning clues | 73.6% | 89.2% | 94.7% |

What this shows:

- **Keyword search is hard to beat on SQuAD.** People wrote the questions while reading the paragraph, so they share many words with it.
- **A small encoder trained from scratch is weak on its own.** With no pretraining it finds the right paragraph first about a quarter of the time.
- **Merging the two lists as equals makes things worse** (72.5% → 49.4% first), because the weaker list pushes good results down.
- **A learned reranker is the right way to combine them.** It gains 1.4 points over keywords alone. Most of that comes from its keyword clues; the meaning clues add 0.3 points.

## Tech stack

| Layer | What we use | Why |
| --- | --- | --- |
| Keyword search | BM25 written in Python and JavaScript (k1 = 0.9, b = 0.4) | The standard keyword ranking, simple to check by hand |
| Meaning search | A sentence encoder in PyTorch, trained from scratch (3.4 million weights) | To learn what dense retrieval can and can't do without a pretrained model |
| Vector index | HNSW written from scratch in JavaScript (`web/hnsw.js`) | The same index type vector databases use, built by hand to understand it |
| Reranker | scikit-learn: a small network with 16 hidden units | Picked over logistic regression by 5-fold cross-validation |
| Browser | Plain JavaScript, one byte per encoder weight | Runs anywhere, nothing sent to a server |
| Data | SQuAD v1.1 (CC BY-SA 4.0, from Wikipedia) | Questions with a known right paragraph |
| Tests | pytest (7 tests) | Search, sentence splitting, the encoder, the index and the browser version stay correct |

## Big picture: how the parts connect

```mermaid
flowchart TD
    Q["Question"] --> K["BM25 keyword search: top 50 paragraphs"]
    Q --> E["Encoder: the question becomes 128 numbers"]
    E --> H["HNSW vector index over every sentence"]
    H --> D["Meaning search: top 50 paragraphs, each scored by its best sentence"]
    K --> M["Merge the two lists"]
    D --> M
    M --> C["12 clues per candidate"]
    C --> R["Reranker: 16 hidden units"]
    R --> A["Best paragraph, with the answering sentence marked"]
```

## Project tree

```txt
hybrid-search/
├── hybrid_search/         ← the Python package
│   ├── data.py            ← SQuAD, sentence splitting, BM25
│   ├── dense.py           ← the sentence encoder
│   └── rerank.py          ← the 12 clues
├── train_dense.py         ← trains the encoder (contrastive loss, hard negatives)
├── evaluate.py            ← every method on the test questions, learns the reranker
├── ablation.py            ← the reranker without the meaning clues
├── bench_index.mjs        ← the vector index benchmark
├── build_index.mjs        ← builds the page's index
├── export_web.py          ← files for the web page
├── get_data.py            ← downloads SQuAD v1.1
├── tests/                 ← 7 tests
├── results/               ← search, reranker, ablation, training and index scores
├── encoder.pt             ← the trained encoder
└── web/                   ← index.html, hybrid-search.js, hnsw.js and the data files
```

## How it works, step by step

### 1. Keyword search

BM25 over each paragraph and its article title, leaving out very common words. It rewards rare question words that appear often in a paragraph, and doesn't reward long paragraphs just for being long.

### 2. Meaning search

Every paragraph is split into sentences, 103,344 in all, each read together with its article title. The encoder turns each sentence and each question into 128 numbers of length 1: word vectors plus hashed letter triples, one convolution (width 3, 256 channels), attention pooling and a projection. A paragraph's meaning score is the score of its best sentence, so the page can also show which sentence answers the question.

### 3. Training the encoder

Contrastive training: in a batch of 256 questions, each question must pick the sentence holding its answer out of 512 candidates. Each question brings one hard candidate: another sentence of the same paragraph, or the closest sentence of a paragraph that keyword search confuses with it. 10 epochs, AdamW, about 38 minutes on one processor core. The epoch kept is the one with the best score on the tune questions, never the test ones.

### 4. Both lists, then the reranker

The keyword and meaning top-50 lists are merged. For each candidate the reranker gets 12 clues: both scores (raw and relative to the best), both ranks, the share of question words found (weighted by rarity), the share of question word pairs found, the best single sentence's share, title words in the question, and two answer-type checks (a "when" question and a year in the text; "how many" and a number). The reranker learned on 8,533 held-out tune questions. Logistic regression scored 73.03% and the 16-unit network 73.09% in cross-validation, so the network was kept.

### 5. The vector index (HNSW)

Checking every vector is slow when there are many. HNSW puts the sentences on layered graphs: a search hops greedily on the sparse top layers, then widens on the bottom one. Two settings decide the trade-off: M (links per point) and ef (how wide the search is).

Finding the 10 closest of all 103,344 sentence vectors, in plain JavaScript on one core (checking every vector takes 21.7 ms per question):

| Graph | ef | Recall, question queries | Recall, sentence queries | Time per question |
| --- | --- | --- | --- | --- |
| M 16, built with ef 100 | 40 | 67.7% | 95.3% | 0.69 ms |
| M 16, built with ef 100 | 160 | 88.1% | 98.0% | 2.27 ms |
| M 32, built with ef 200 | 40 | 80.1% | 99.0% | 1.02 ms |
| M 32, built with ef 200 | 160 | 95.8% | 99.7% | 3.29 ms |

The web page uses M 32 over its 10,418 sentences.

## Keeping the test fair

- The test questions come from SQuAD's dev set, whose 48 articles are not in SQuAD's training set.
- Every 10th training article (44 articles, 8,533 questions) was held out as a tune set. The encoder never trained on it. The reranker learned on it, and its form was picked by cross-validation on it.
- The test questions were scored once.

## Problems we hit & how we fixed them

| Problem | Cause | Fix |
| --- | --- | --- |
| Merging the two lists as equals dropped the first-place hits from 72.5% to 49.4% | Reciprocal rank fusion trusts both lists the same, and the meaning list is much weaker | A learned reranker that weighs each clue |
| The encoder alone found the right paragraph first only 26.2% of the time | No pretraining, and only 79,066 training questions | Hard candidates in training, and the reranker uses meaning only as one clue among 12 |
| The vector index found questions' neighbours much worse than sentences' (67.7% against 95.3% at ef 40) | A question's closest sentences are farther away (mean distance 0.48 against 0.35), and graph indexes find such queries harder to navigate | A denser graph, M 32 built with ef 200, which closes most of the gap |
| Would the browser encoder match PyTorch? | One-byte weights and a JavaScript rewrite could drift | A test compares the vectors from both |

## What I learned

- BM25 is a very strong baseline. Always measure against it before adding anything.
- Dense retrieval needs pretraining to shine; trained from scratch it is only a helper.
- Fusing ranked lists as equals can hurt. A reranker that learns how much to trust each signal is the fix.
- HNSW: how M and ef trade recall for speed, and why queries from a different distribution are harder.
- An ablation (taking one part out) shows where the gain really comes from.

## Running it

```txt
pip install -r requirements.txt
python get_data.py          # SQuAD v1.1, about 35 MB
python train_dense.py       # about 40 minutes on one processor core
python evaluate.py          # every method on the test questions, learns the reranker
python ablation.py          # the reranker without the meaning clues
python export_web.py        # files for the web page, and the page's index
node bench_index.mjs        # the vector index benchmark
python -m pytest tests
python -m http.server -d web   # then open http://localhost:8000
```

The trained encoder (`encoder.pt`) and all scores (results/) are included.

## Limits

- The encoder is small and has no pretraining, so it only helps a little.
- SQuAD favours keyword search. Questions written in different words from the text would favour meaning search more.
- The sentence splitter is a simple rule, so abbreviations like "U.S." can split a sentence early.
- The web page searches only the 2,067 test paragraphs.

## What's next

1. Swap in a small pretrained sentence encoder and measure the difference honestly.
2. Add the answer step: a model that reads the found sentence and writes the answer (the "generation" half of RAG).
3. Test on questions written in different words from the text, where meaning search should matter more.
