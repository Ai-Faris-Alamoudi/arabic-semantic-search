# Arabic Semantic Search Engine

**A comparison of lexical and dense retrieval for Arabic.**

A search engine over 500,000 Arabic Wikipedia passages, plus a fair comparison of three retrieval methods on the Arabic part of the [MIRACL](https://github.com/project-miracl/miracl) benchmark:

| Method | Type | Implementation |
|---|---|---|
| **TF-IDF** | Lexical (word matching) | scikit-learn |
| **BM25** | Lexical (word matching) | Own sparse-matrix implementation |
| **multilingual-e5-small** | Semantic (meaning) | Sentence Transformers, used as is (no training) |

All three use the same corpus, the same 2,896 official dev queries and the same official relevance judgments.

## Results

| Method | nDCG@10 | MRR@10 | Precision@10 | Recall@10 | Median latency |
|---|---|---|---|---|---|
| TF-IDF | 0.366 | 0.370 | 0.089 | 0.504 | ≈ 60–70 ms |
| BM25 | 0.539 | 0.549 | 0.126 | 0.682 | ≈ 60–65 ms |
| **E5** | **0.772** | **0.790** | **0.167** | **0.883** | **≈ 40–50 ms** |

> **Note:** `multilingual-e5-small` was fine-tuned by its authors on the MIRACL **training** set (model card). It never saw the dev queries or their judgments, so there is no data leakage, but this is an **in-domain** result, not zero-shot. The lexical methods were used without any tuning.

![Retrieval quality](results/figures/metrics_comparison.png)

**Main findings**
- **E5 is the best method** on every metric (+0.23 nDCG@10 over BM25, +0.41 over TF-IDF). All differences are statistically significant (paired t-test, p < 0.01).
- **BM25 clearly beats TF-IDF** (+0.17 nDCG@10): repeated words saturate and long passages are penalized.
- **Lexical search wins** on exact rare names and unusual spellings, e.g. `ميدان تيانمين` or the engine `سي اف ام 56`.
- **Semantic search wins** when the query and the answer use different words (`توفي` / `وفاة`) and on "what is / where is" questions.

![nDCG@10 by word overlap](results/figures/ndcg_by_word_overlap.png)

When the relevant passage shares few words with the query, BM25 drops to 0.37 nDCG@10 while E5 stays at 0.73.

**Speed:** all three methods answer in well under 0.1 s per query on a laptop. E5 is fastest here mainly because it uses the GPU and multi-threaded NumPy, while the sparse products run on one CPU thread. The one-time costs differ: ≈ 16–20 s to build each lexical index vs ≈ 12 min to encode all passages with E5 on the GPU.

## Example

```python
show_results("كيف أتعلم البرمجة من الصفر؟", method="semantic", top_k=5)
```

Top titles for three queries (`notebooks/07_search_engine.ipynb`):

| Query | TF-IDF | BM25 | E5 |
|---|---|---|---|
| ما هي أعراض نقص فيتامين د؟ | نقص فيتامين د | مرض ميرك | فرط الفيتامين د |
| من هو مؤسس الدولة الأموية؟ | الدولة الأموية | عبد الله البلنسي | الدولة الأموية |
| كيف أتعلم البرمجة من الصفر؟ | أسلوب البرمجة | لغة برمجة | لغة برمجة |

## Dataset

- **MIRACL Arabic** (Arabic Wikipedia passages, human relevance judgments): train 3,495 queries, dev 2,896 queries. The test split has no public judgments.
- **Corpus sample:** the full corpus has 2,061,414 passages. To fit a laptop, we keep **500,000**: all 44,379 judged passages (train + dev) plus 455,621 random passages (`seed = 42`).
- **Train** queries are used only for checks; **dev** is used only for the final evaluation. Nothing was tuned on dev.

## Methods

- **Preprocessing (lexical methods only):** light Arabic normalization: remove diacritics and tatweel, unify `أ إ آ → ا`, `ى → ي`, `ة → ه`, remove punctuation. No stemming, no stopword removal.
- **TF-IDF:** unigrams, cosine similarity.
- **BM25:** weights precomputed in a sparse matrix, so a search is one matrix multiplication (`k1 = 0.9`, `b = 0.4`, the defaults of the official MIRACL BM25 baseline). Checked against the `rank-bm25` library.
- **E5:** `intfloat/multilingual-e5-small` (384 dimensions), `query:` / `passage:` prefixes, original text, float16 on the GPU.
- **Evaluation:** [ranx](https://github.com/AmenRa/ranx); nDCG@10 is the main metric. Passages that were never judged count as non-relevant.

## Project structure

```text
arabic-semantic-search/
├── notebooks/
│   ├── 01_data_exploration.ipynb    # download MIRACL Arabic, build the 500k corpus
│   ├── 02_text_preprocessing.ipynb  # Arabic normalization for the lexical methods
│   ├── 03_tfidf_search.ipynb        # TF-IDF index and search
│   ├── 04_bm25_search.ipynb         # BM25 index and search
│   ├── 05_semantic_search.ipynb     # E5 embeddings and search
│   ├── 06_evaluation.ipynb          # metrics, significance tests, analysis, figures
│   └── 07_search_engine.ipynb       # search with any method
├── results/                         # metrics.csv, dev runs, latency, figures
├── requirements.txt
├── LICENSE
└── README.md
```

`data/` and `artifacts/` (≈ 1 GB) are not in the repository; the notebooks recreate them.

## How to run

Tested on Windows 11, Python 3.11, NVIDIA RTX 3050 (4 GB), 16 GB RAM.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate

# 1. PyTorch with CUDA (choose the index that matches your GPU driver: https://pytorch.org)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

# 2. Everything else
pip install -r requirements.txt
```

Then run the notebooks in order, **01 → 07**:

| Notebook | Time (approx.) |
|---|---|
| 01 — download (~320 MB) and sampling | a few minutes |
| 02 — normalization | ≈ 10 s |
| 03 / 04 — TF-IDF / BM25 indexes | ≈ 20 s each |
| 05 — E5 encoding (GPU) | ≈ 12 min (loaded from disk afterwards) |
| 06 — evaluation of 2,896 queries × 3 methods | ≈ 10 min |
| 07 — search engine | ≈ 15 s to load |

Without a GPU, E5 runs on the CPU (much slower encoding).

## Limitations

- **E5 is not zero-shot here:** it was fine-tuned on MIRACL training data (16 languages) and Mr. TyDi, so the task and the Wikipedia domain are familiar to it. Dev queries and judgments were not seen.
- **Sampled corpus:** 500k of 2.06M passages. Scores are higher than on the full corpus and **not comparable with published MIRACL results**. The comparison between the three methods is fair (same corpus, queries and judgments).
- **Judged passages are over-represented** (≈ 9% of our corpus vs ≈ 2% of the full corpus) and about twice as long as random passages.
- **Unequal judgment coverage:** only 25% of TF-IDF's top-10 results were judged, vs 40% for BM25 and 48% for E5. Unjudged passages count as non-relevant, so TF-IDF (and less so BM25) may be underestimated.
- **Judgment noise:** some judgments are questionable (e.g. for a "Breaking Bad" query, the passage judged relevant is about Michael Jackson's album *Bad*).
- **Simple lexical setup:** no stemming and default BM25 parameters. Tuning them might narrow the gap (not tested).
- **Latency** was measured on one laptop, one query at a time, with different hardware for the two approaches (CPU vs GPU + CPU). Real lexical search engines use inverted indexes and are usually much faster than a full sparse-matrix product.
- **Truncation:** E5 reads at most 512 tokens; ≈ 1.3% of passages are longer.

## Acknowledgements

- **MIRACL** (Apache 2.0): Zhang et al., *MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages*, TACL 2023. [Paper](https://aclanthology.org/2023.tacl-1.63/) · [Hugging Face](https://huggingface.co/datasets/miracl/miracl). Passages come from Arabic Wikipedia.
- **multilingual-e5-small** (MIT): Wang et al., *Multilingual E5 Text Embeddings: A Technical Report*, 2024. [Model card](https://huggingface.co/intfloat/multilingual-e5-small).
- **ranx**, **scikit-learn**, **Sentence Transformers**, **PyTorch**.

## License

The code in this repository is released under the [MIT License](LICENSE). The MIRACL data and the E5 model are not included; they keep their own licenses (Apache 2.0 and MIT).
