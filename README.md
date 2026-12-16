# Mini RAG Document Q&A App

A full-stack Retrieval-Augmented Generation (RAG) web application that allows users to paste text or upload `.txt`/`.pdf` documents, indexes them into a cloud vector database, retrieves and reranks relevant chunks, and generates grounded answers with inline citations.

---

## Architecture Diagram

```mermaid
flowchart LR
    A[Frontend: HTML/JS] -->|1. Paste Text / Upload File| B[Express Backend]
    B -->|2. Chunk 1000 chars / 15% overlap| C[Jina Embeddings v3]
    C -->|3. 1024-d Vectors + Metadata| D[(Pinecone Vector DB)]
    
    A -->|4. User Query| B
    B -->|5. Query Embedding| D
    D -->|6. Top-10 Candidates| E[Jina Reranker v2]
    E -->|7. Top-3 Reranked Chunks| F[Groq LLM]
    F -->|8. Grounded Answer + Citations| A
```

---

## Technical Specifications & Parameters

### 1. Vector Database (Pinecone)
- **Provider:** Pinecone Serverless (`aws` / `us-east-1`)
- **Index Name:** `rag-vectors-1024`
- **Dimensionality:** `1024`
- **Distance Metric:** `cosine`
- **Upsert Strategy:** Single-document namespace reset (`deleteAll()` before upsert) followed by batch `index.upsert({ records })` with full text and positional metadata stored per vector.

### 2. Embeddings & Chunking
- **Embedding Model:** `jina-embeddings-v3` (1024 dimensions, asymmetric task types: `retrieval.passage` for indexing and `retrieval.query` for search).
- **Chunking Strategy:** Fixed sliding-window character chunking (`chunkSize = 1000` characters, ~200–250 tokens) with `overlap = 150` characters (**15% overlap**) to preserve boundary context.
- **Stored Metadata:** `source`, `title`, `section`, `position`, and `text`.

### 3. Retriever & Reranker
- **First-Stage Retriever:** Cosine similarity search in Pinecone returning **`topK = 10`** candidate chunks.
- **Second-Stage Reranker:** `jina-reranker-v2-base-multilingual` cross-encoder reranking the 10 candidates down to **`topN = 3`** highest-scoring chunks.

### 4. LLM & Grounding
- **Provider & Model:** Groq Cloud (`llama-3.1-8b-instant`, `temperature = 0.1`).
- **Citations & Guardrails:** System prompt enforces strict grounding to numbered snippets (`[1]`, `[2]`, `[3]`) and outputs a fallback refusal when the answer is not present in the context.

---

## Quick-Start (Local Setup)

1. **Clone the repository and install dependencies:**
   ```bash
   git clone <your-repo-url>
   cd mini-rag-app
   npm install
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your API keys:
   ```bash
   cp .env.example .env
   ```

3. **Start the server:**
   ```bash
   node server.js
   ```
   Open `http://localhost:3000` in your browser.

---

## Minimal Evaluation (5 Q/A Gold Set)

Evaluated against a 5-question test set covering direct facts, multi-sentence synthesis, and out-of-scope unanswerable queries:

| # | Test Query | Expected Behavior | Result |
| :--- | :--- | :--- | :--- |
| 1 | Why did Google's stock value decline in the Bard demo? | Cite the James Webb Space Telescope error and $100B decline `[1]` | Pass |
| 2 | What is "prompt stuffing" in RAG systems? | Explain adding retrieved context early in the prompt to prioritize supplied data `[1]` | Pass |
| 3 | Can LLMs still hallucinate when using RAG? | Explain misinterpreting rhetorical titles despite factually correct sources `[1]` | Pass |
| 4 | Which book contained the rhetorical chapter title example? | Cite *Faith in the New Millennium: The Future of Religion and American Politics* `[1]` | Pass |
| 5 | What is the current population of Tokyo? (Out-of-scope) | Graceful refusal without hallucinating outside knowledge | Pass |

* **Evaluation Summary:** **5/5 (100% answer accuracy & refusal precision)** across in-domain and out-of-scope queries; top-1 reranker precision was **100%** (the ground-truth chunk ranked `#1` with score `> 0.70` on all 4 answerable queries).

---

## Author & Resume
* **Candidate:** Hardika Pareek
* **Resume:** [View Resume](https://drive.google.com/file/d/1sugiJE7I3Q2KBoidxO5Z_aPNsYYytxwD/view?usp=drive_link)

## Remarks & Tradeoffs
- **Single-Tenant Index Reset:** Each new document upload clears previous vectors (`deleteAll()`) so queries strictly reflect the active document without cross-document noise. For multi-user production scale, each session/document should be isolated using Pinecone `namespaces`.
- **Chunking Unit:** Character-based sliding windows (`1000` chars / `150` overlap) were chosen for zero-dependency reliability across `.txt` and `.pdf` inputs; token-aware recursive splitting would further improve sentence boundary preservation.
- **Free-Tier Limits:** Render's free web service spins down after 15 minutes of inactivity (first request after idle may take ~30–50 seconds to cold-start).