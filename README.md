# Immigration Policy RAG: Cited Q&A over Official U.S. Immigration Documents

A Retrieval-Augmented Generation (RAG) system that answers questions about **F-1 OPT, CPT and H-1B change of status** using only official USCIS, ICE and Federal Register documents, and cites the **document and page** behind every statement.

The system is designed to be **trustworthy rather than merely fluent**. It tracks each source's legal status (in force, proposed, blocked by a court), filters out rules that are not in effect, and is instructed to say *"the documents don't answer this"* instead of guessing.

> Answers are general information, not legal advice.

---

## Example

```text
$ python step6_answer.py "What is Day 1 CPT?"

The provided documents don't answer this. They never use or define the term "Day 1 CPT."

They do cover related points:
- General CPT rule: Students must generally have completed one full academic year and be
  lawfully enrolled full-time at an SEVP-certified school [1].
- Possible exception: Students in master's or doctorate programs that require immediate
  participation in CPT are exempt from the one-academic-year rule [2]. The excerpts don't
  link this exception to the term "Day 1 CPT."
- One year or more of full-time CPT makes a student ineligible for post-completion OPT at
  the same educational level [1][4].

This is general information, not legal advice.

Sources:
  [1] USCIS Policy Manual, Vol. 2, Part F, Ch. 5 - Practical Training, page 2 - https://www.uscis.gov/...
  ...
```

"Day 1 CPT" is an informal term that doesn't appear in the source documents. The model surfaces the relevant rule but **declines to assert a connection the sources don't make**. That's the grounding behaviour this project is built around.

---

## Features

- **Grounded answers with citations:** every fact is tied to a numbered excerpt and its source page and URL.
- **Legal-status awareness:** each document is labelled `in_force`, `guidance`, `proposed` or `enjoined`. Enjoined (court-blocked) rules are excluded at retrieval time, and proposed rules are explicitly flagged as not in effect.
- **Hallucination guardrails:** the model is instructed to answer only from retrieved excerpts and to state clearly when they don't cover the question.
- **Fully local retrieval:** embeddings and the vector index run on-device. Only the top 5 excerpts per question are sent to the LLM.
- **Cost visibility:** token usage is reported for every answer.

---

## Architecture

```text
INDEXING (offline, re-run when documents change)
  PDFs ─► text extraction ─► cleaning ─► sentence-aware chunking (~1,000 chars)
       ─► metadata from sources.json (title, status, date, URL)
       ─► embeddings (all-MiniLM-L6-v2, 384-dim) ─► ChromaDB (persistent)

QUERY (per question)
  question ─► embed ─► top-5 similarity search (status ≠ enjoined)
           ─► numbered excerpts [1]..[5] + guardrail system prompt
           ─► Claude ─► cited answer + source list
```

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.13 |
| PDF extraction | `pypdf` (+ `fonttools` for symbol fonts) |
| Embeddings | `all-MiniLM-L6-v2` via ChromaDB's ONNX runtime (local, no PyTorch) |
| Vector store | ChromaDB (persistent, local) |
| LLM | Anthropic Claude (`claude-sonnet-5-5`) via the `anthropic` SDK |
| Secrets | `python-dotenv` (`.env`, excluded from version control) |

---

## Project structure

```text
.
├── docs/                  # Source PDFs (official U.S. government publications)
├── data/                  # Generated artifacts (git-ignored, fully rebuildable)
│   ├── chunks.jsonl       #   labelled chunks, one JSON object per line
│   └── chroma/            #   persistent vector index
├── sources.json           # Per-document metadata: title, legal status, date, URL
├── step1_load.py          # Validates text extraction (flags scanned/empty pages)
├── step2_chunk.py         # Cleans, chunks and labels the text
├── step3_embed.py         # Small demo of semantic similarity between sentences
├── step4_index.py         # Embeds all chunks and builds the ChromaDB index
├── step5_search.py        # Retrieval only, for debugging search quality
├── step6_answer.py        # End-to-end RAG: retrieve + generate cited answer
├── requirements.txt
└── .env.example           # Template for the API key
```

## Source corpus

| Document | Status |
|---|---|
| USCIS Policy Manual, Vol. 2, Part F, Ch. 5: Practical Training (CPT, OPT, STEM OPT, cap-gap) | guidance |
| Form I-765 Instructions (OPT employment authorization) | guidance |
| Form I-129 Instructions (H-1B petition) | guidance |
| ICE SEVP Practical Training Overview | guidance |
| H-1B Weighted Selection Final Rule (FR Doc. 2025-23853) | in_force |
| OPT Fees Proposed Rule (FR Doc. 2026-20660) | proposed |
| Fixed Period of Admission / end of Duration of Status Final Rule (FR Doc. 2026-14439) | enjoined |

The corpus is **~2,700 chunks** from 7 documents. Statuses reflect the time of indexing and are maintained in `sources.json`.

---

## Getting started

```bash
git clone <this-repo>
cd <this-repo>
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env              # then add your Anthropic API key to .env
```

Build the index and ask a question:

```bash
python step1_load.py              # check every PDF has extractable text
python step2_chunk.py             # -> data/chunks.jsonl
python step4_index.py             # -> data/chroma/
python step6_answer.py "Can I change status from F-1 to H-1B?"
```

Debug retrieval without calling the LLM:

```bash
python step5_search.py "Can I work before my EAD arrives?"
```

---

## Design decisions

### Document metadata as a first-class concern
Immigration rules exist in several legal states at once: final, proposed, and enjoined by a court. A naive RAG system treats all text equally and can present a *proposed* $70,000 OPT fee as current law. Each document therefore carries a `status` label in `sources.json` that is propagated to every chunk:
- **`enjoined`** documents are excluded at query time (`where={"status": {"$ne": "enjoined"}}`).
- **`proposed`** documents remain searchable for context, but the model must flag them as not in effect.

Metadata lives in a separate file rather than in file names, so source files keep their official names and a status change is a one-line edit.

### Text cleaning
- **Dash normalization:** source PDFs use non-breaking hyphens (`H‑1B`) and en dashes, while users type `H-1B`. All dash variants are normalized to `-` so the same term matches either way.
- **De-hyphenation and whitespace collapsing:** rejoins words broken across lines and reflows three-column Federal Register layouts into continuous sentences. The steps run in a deliberate order (dashes → line-break joins → whitespace) so each one sees the input it expects.
- **Clean ingestion:** browser-generated headers and footers (timestamps, URLs, page counters) were removed at source, because they were being embedded into every chunk.

### Chunking
| Parameter | Value | Rationale |
|---|---|---|
| Size | ~1,000 characters | Bounded by the embedding model's 256-token input limit (longer input is silently truncated). It also roughly matches the length of one legal rule with its conditions. |
| Boundaries | Sentence-aware | Chunks never end mid-sentence. |
| Overlap | 1 sentence | Keeps rules that straddle a chunk boundary intact in at least one chunk. |
| Page scope | Within a page | Keeps page-level citations exact. A sentence spanning two pages is split; this trade-off was accepted. |
| Minimum | 100 characters | Drops headers, footers and page numbers. |

### Embeddings and vector store
- **`all-MiniLM-L6-v2` (ONNX, via ChromaDB):** runs locally with a small footprint and no PyTorch dependency, and keeps source text on-device during indexing. The trade-off is weaker domain precision on legal text (see *Limitations*).
- **ChromaDB, persistent:** stores vectors, text and metadata together, supports metadata filters, and indexes once instead of per query. The index is rebuilt from scratch on each run, so it never holds stale or duplicate chunks.

### Retrieval
- **Top-k = 5:** enough context for multi-part answers while keeping prompts small (~1.5–2.5K input tokens).
- **Corpus imbalance:** the enjoined 553-page rule alone produced roughly half of all chunks, mostly agency responses to public comments, and dominated unfiltered results. Status filtering removes it from retrieval without deleting it from the corpus.

### Generation
- **Numbered excerpts** (`[1]..[5]`) give the model precise citation targets and let readers trace every fact to a page.
- **System-prompt guardrails:** answer only from excerpts; cite every fact; explicitly state when the excerpts don't answer the question; ignore irrelevant excerpts; flag proposed rules; include a not-legal-advice notice.
- **Robust response parsing:** the model returns typed content blocks, including reasoning blocks before the answer. The code extracts only `text` blocks instead of assuming the answer is at a fixed position.
- **Token budget:** `max_tokens=4000`, because reasoning tokens count toward the limit (a 1,000-token cap truncated answers). Truncation is detected through `stop_reason` and reported.

### Security
- The API key is read from `.env` via `python-dotenv` and never appears in source code. `.env` is git-ignored, and `.env.example` documents the expected variable.

---

## Evaluation (qualitative, current)

| Query | Retrieval | Answer |
|---|---|---|
| Can I change status from F-1 to H-1B? | Top results from the Policy Manual (cap-gap, timely filing, travel while pending); similarity ≈ 0.60 | Complete and fully cited; explicitly lists what the sources don't cover |
| Can I work before my EAD arrives? | Mixed: relevant OPT pages plus keyword-driven noise from unrelated EAD categories; similarity ≈ 0.45 | Correct core answer; identifies an unanswered nuance (approval vs. physical card); includes some off-topic context |
| What is Day 1 CPT? | Weak; the term isn't in the corpus | Declines to define the term; surfaces the underlying regulatory exception without over-claiming |

A quantitative retrieval benchmark is the first roadmap item.

---

## Limitations

- **General-purpose embedding model:** moderate similarity scores (~0.4–0.6), and keyword-adjacent noise (e.g. unrelated chunks that mention "EAD").
- **Regulation text not yet indexed:** 8 CFR 214.2(f) and (h) are missing, so answers that depend on exact regulatory language are partial.
- **Corpus imbalance:** long Federal Register rules outnumber shorter, more practical guidance.
- **Untuned parameters:** chunk size, overlap and top-k are reasoned defaults, not yet benchmarked.
- **Single-turn only:** no conversation memory for follow-up questions.
- **Point-in-time corpus:** sources must be refreshed and re-indexed as policy changes.

## Roadmap

1. **Retrieval evaluation harness:** a labelled question set with expected source pages, measuring hit-rate@5 and MRR.
2. **Retrieval improvements, benchmarked individually:** a retrieval-tuned embedding model (e.g. `bge-small-en-v1.5`, 512-token input), hybrid BM25 + vector search for exact terms (`CPT`, `I-983`, `cap-gap`), and a cross-encoder reranker over the top 20.
3. **Corpus expansion:** 8 CFR 214.2(f), 214.2(h) and Part 248.
4. **Chat UI** (Streamlit) with rendered citations and source links.
5. **Multi-turn conversation** with query rewriting for follow-ups.

---

## Disclaimer

This project is for educational purposes. It does not provide legal advice. Immigration rules change frequently; always verify against the linked official sources and consult a qualified immigration attorney.

Source documents are publications of the U.S. government.
