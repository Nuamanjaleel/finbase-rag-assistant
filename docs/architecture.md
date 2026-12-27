# Architecture

```mermaid
flowchart TB
  subgraph Ingestion["Ingestion (runs once; reused while PDFs and settings are unchanged)"]
    P[6 FinBase PDFs<br/>data/sample_1..6.pdf] --> L[loader.py<br/>pypdf, page by page]
    L --> C[preprocess.py<br/>fix ₹ glyph, bullets, TOC,<br/>re-join wrapped lines]
    C --> K[chunking.py<br/>section-aware + FAQ-aware chunks<br/>duplicate FAQs collapsed<br/>metadata: source, category, section, page, clauses]
    K --> E[all-MiniLM-L6-v2<br/>384-dim embeddings]
    E --> V[(ChromaDB<br/>persistent, cosine,<br/>fingerprinted index)]
    K --> B[BM25 keyword index<br/>in memory]
  end
  subgraph Query["Question answering"]
    U[Customer question<br/>+ session history] --> RW[Follow-up rewrite<br/>to standalone question]
    RW --> VS[Vector search top-12]
    RW --> KS[BM25 top-12]
    V --> VS
    B --> KS
    VS --> F[Reciprocal Rank Fusion<br/>top-6]
    KS --> F
    F --> G{Relevance gate<br/>best cosine distance ≤ 0.62?}
    G -- no --> NF[Fixed 'not found' reply<br/>LLM not called]
    G -- yes --> LLM[Groq LLM, temperature 0<br/>grounded JSON prompt]
    LLM --> CIT[Citations built from the<br/>metadata of passages the LLM used]
    CIT --> R[Answer + sources + confidence]
  end
  R --> UI[Streamlit chat UI]
  R --> API[FastAPI POST /api/chat]
```
