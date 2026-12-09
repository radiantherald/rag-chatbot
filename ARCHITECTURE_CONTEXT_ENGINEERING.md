# Context Engineering vs. Legacy RAG: A Practical Architecture Guide

Modern LLMs ship with 32k–1M+ token context windows, strong instruction following, and multi-document reasoning. Yet most document Q&A systems still rely on **Legacy Vector RAG**—an architecture invented when models had 4k token limits.

This guide explains how **Context Engineering** replaces every layer of legacy RAG, why it works **without an embedding model or vector database**, and how to design the full ingestion, storage, and retrieval pipeline.

---

## 1. Why Replace Legacy Vector RAG?

Legacy RAG treats every document corpus like an unstructured pile of paragraphs and hopes cosine similarity over small fragments surfaces the right answer. That breaks down on structured, high-precision domains (compliance, legal, policy, financial, technical manuals):

1. **Fragmented Clauses & Broken Tables**: Splitting documents into fixed 500–1,000 token chunks cuts numbered rules, tables, footnotes, and multi-page annexures in half.
2. **Version & Supersession Blindness**: Dense embeddings match *topic similarity*, not *validity*. A query about a rule retrieves an outdated, superseded policy just as strongly as the currently active one.
3. **No Corpus-Wide Visibility**: Top-$k$ fragment retrieval only shows the model $k$ isolated snippets. It fails on library-wide questions (*"Which policies are active vs. superseded?"*, *"Compare Document A and Document B"*).
4. **Embedding & Re-Indexing Tax**: Changing chunk sizes or upgrading embedding models forces a full re-embedding pass and extra infrastructure (vector DB + reranker + embedding model VRAM).
5. **Weak Numeric / Tabular Accuracy**: Turning spreadsheets into text chunks causes LLMs to miscount rows or miscalculate aggregates.

---

## 2. Layer-by-Layer Comparison: Legacy RAG vs. Context Engineering

| Architectural Layer | Legacy Vector RAG | Context Engineering |
| :--- | :--- | :--- |
| **1. Document Parsing** | Extracts raw text only; often ignores scanned stamps or embedded charts. | **Hybrid Extraction:** Preserves page/section boundaries; uses Vision/OCR for scanned pages, stamps, and diagrams, with content-hash caching. |
| **2. Chunking** | Fixed-size overlapping token/character chunks. | **No lossy chunking:** Stores full documents **losslessly by natural boundary** (page, section, or spreadsheet row-group) with extracted headings. |
| **3. Indexing ("Embedding")** | Runs an embedding model over every chunk to produce opaque float vectors. | **Zero embeddings:** Extracts a structured **Metadata Registry** (title, ID/reference, date, status, cross-references, audience/scope) and builds a compact **Manifest**. |
| **4. Storage** | Vector database (Chroma, FAISS, Pinecone, Milvus). | **Human-readable JSON / document store** indexed by source and page number, plus pickled/SQL DataFrames for tabular files. |
| **5. Retrieval** | Embeds the user query → Approximate Nearest Neighbor (cosine top-$k$) → optional cross-encoder reranker. | **Budget-Aware Context Planner:**<br>1. Small/medium libraries → **All-fit lossless injection**.<br>2. Large libraries → **Lexical + LLM Manifest Routing** → **Section-Zoom** (headers + matching pages + `±1` neighbors). |
| **6. Tabular Queries** | Retrieves a few CSV/Excel rows as text and asks the LLM to guess totals. | **Deterministic Code/DataFrame Execution:** Routes count/percentage/aggregation queries directly to exact tabular computation. |
| **7. Generation** | Single prompt stuffed with $k$ unordered chunks. | **Multi-Step / Multi-Agent Pipeline:** Query reformulation, intent & supersession routing, specialist comparison/impact analysis, and grounded synthesis. |

---

## 3. How We Make Do Without an Embedding Model

The biggest mental shift in Context Engineering is realizing **you do not need dense vector geometry to find relevant information** when you have structured navigation + long-context LLMs.

Instead of an embedding model, retrieval relies on **four lightweight, deterministic + LLM-native mechanisms**:

### A. Always-On Corpus Manifest (Structural Compression)
Rather than compressing document *body text* into vectors, we compress **document identity** into a compact XML/JSON **Manifest** (~400–600 characters per document) that always sits in the prompt:
- Filename / Document ID
- Official Reference Number, Issue Date, Effective Date
- Lifecycle Status (`Active`, `Superseded`, `Amended`) and `SupersededBy` links
- Subject, Addressee, Audience/Teams, Page & Character count

**Why this beats embeddings:** An embedding model cannot tell you which of 20 documents is the newest or which one superseded another. A 10 KB manifest gives the LLM **100% awareness of the entire library** in ~2,500 tokens.

### B. All-Fit Lossless Fast Path
With modern 32k–128k+ context windows, if the total active library fits inside the prompt budget (e.g., $\le 85\%$ of a 90,000-character / ~22.5k-token budget), **skip retrieval filtering altogether** and pack the entire library cleanly into the prompt.
- **Recall = 100%**. Zero risk of a missed synonym or poorly ranked chunk.

### C. Fast Lexical Scoring + LLM Manifest Routing (When the Library Exceeds the Budget)
Once the library grows beyond the context budget:
1. **Lexical Scoring (Zero ML Overhead)**: Score each document by keyword and phrase overlap against both its **manifest fields** (heavily weighted) and its **full page text**, prioritizing active documents and dropping zero-match files.
2. **LLM Manifest Router (Semantic Fallback)**: If lexical scoring is ambiguous (e.g., the user used synonyms or conceptual phrasing), ask the LLM to read **only the tiny Manifest** and return the top 1–5 most relevant document IDs.
   - Because the LLM understands semantics, acronyms, and regulatory concepts natively, **the LLM itself replaces the embedding model** for semantic routing—without maintaining a separate vector index.

### D. Section-Zoom with Neighbor Expansion (`±1` Pages)
When a selected document is large (e.g., a 30-page manual or 100-page specification) and cannot fit verbatim:
1. **Always keep Pages 1–2** (cover metadata, scope, table of contents).
2. **Score individual pages** lexically for the user's question and pick the highest-signal pages.
3. **Expand `±1` neighbor pages** around every matched page so multi-page clauses, conditions, and tables are never cut off at a page break.
4. **Append an Omitted-Pages Outline** (page labels + extracted section headings) so the LLM knows what else exists in the document.

---

## 4. End-to-End Storage & Retrieval Pipeline

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. INGESTION & STORAGE (Zero Embeddings)                                │
│                                                                         │
│  Documents (PDF / DOCX / XLSX / CSV / Images)                           │
│    ├── Native Text Extraction + Content-Hash Cached Vision/OCR          │
│    ├── Lossless Page/Row Store (JSON, indexed by source & page)         │
│    ├── Metadata & Lifecycle Registry (JSON: refs, dates, supersessions) │
│    └── Tabular Store (DataFrames for exact CSV/Excel analytics)         │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. QUERY & CONTEXT PLANNING                                             │
│                                                                         │
│  User Query (+ recent conversation turns)                               │
│    ├── Standalone Query Rewrite (resolves follow-up pronouns)           │
│    ├── Tabular Analytics Check ──(yes)──> Deterministic DataFrame Math  │
│    ├── Explicit Mentions / Compare Mode? ──> Force target documents     │
│    ├── Total Library <= Context Budget?  ──> Lossless Full Library      │
│    └── Larger Library ──> Lexical Scoring + LLM Manifest Router         │
│                           └── Supersession Auto-Expansion               │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. BUDGETED ASSEMBLY & SYNTHESIS                                        │
│                                                                         │
│  Chronological Ordering (Older -> Newer)                                │
│    ├── Fit full documents when within budget share                      │
│    ├── Otherwise Section-Zoom (Pages 1–2 + matched ±1 neighbors)        │
│    └── Specialist Agents (Comparison / Applicability) -> Final Answer   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Practical Benefits & Scaling Strategy

### Benefits Over Legacy RAG
- **Higher Accuracy on Complex Questions**: Full clauses, intact tables, and explicit chronology eliminate half-read rules and silent hallucinations.
- **Simpler Infrastructure**: No vector DB service, no embedding GPU memory, no chunk-tuning headaches, and human-inspectable JSON storage.
- **Model Independence**: Swap LLMs anytime without re-indexing or re-embedding your corpus.

### Scaling to Very Large Libraries (1,000+ Documents)
Context Engineering does not hit a wall as libraries grow—it composes cleanly:
1. **Curated Libraries (1–150 docs)**: Manifest + Lexical Scoring + LLM Manifest Router + Section-Zoom works out of the box with zero vector infrastructure.
2. **Enterprise Scale (1,000+ docs)**: Keep the exact same lossless page store and metadata registry, and simply place a fast **BM25 / full-text search pre-filter** in front of the Manifest Router to narrow 5,000 documents down to the top 30–50 candidates before Context Engineering takes over.
