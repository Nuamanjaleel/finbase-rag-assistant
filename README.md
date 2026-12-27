# FinBase Customer Support Assistant (RAG)

An AI customer-support assistant for **FinBase** that answers questions **only** from the six official policy PDFs (fixed deposits, UPI and payments, credit cards, savings accounts, personal loans, KYC and security). Every answer shows the source document, section and page, and the assistant says clearly when the answer is not in the knowledge base.

**Live demo:** https://finbase-rag-nuaman.streamlit.app/
**Video walkthrough:** _added after recording_

## Features
- **Ingestion pipeline:** PDF extraction, cleaning (restores the ₹ symbol that the PDFs encode as a square), section-aware and FAQ-aware chunking with full metadata.
- **Hybrid retrieval:** semantic vector search (all-MiniLM-L6-v2 + ChromaDB) combined with BM25 keyword search through Reciprocal Rank Fusion.
- **Hallucination safeguards:** a relevance gate, a grounded JSON prompt, citations built from real metadata, rules for exact numbers, and prompt-injection rules.
- **Follow-up questions:** session memory plus LLM query rewriting ("What about senior citizens?" becomes a full question before retrieval).
- **Evaluation:** a 29-question test set with Hit@K, Precision@K, Recall@K, MRR, answer correctness, citation accuracy, a numeric hallucination check, abstention and prompt-injection tests.
- **Interfaces:** a Streamlit chat UI (deployed) and a FastAPI REST API with Swagger docs.
- **Tests:** offline unit tests for extraction, cleaning, chunking and BM25.

## Tech stack and why
| Component | Choice | Reason |
|---|---|---|
| PDF extraction | pypdf | Pure Python, easy to deploy; text quality checked manually against the PDFs |
| Chunking | Custom section/FAQ-aware chunker | Keeps headings with their content, one FAQ per chunk, and collapses 100 FAQs that are really 10 questions repeated |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | Free, local, fast on CPU, strong on short English text; no data leaves the server |
| Vector DB | ChromaDB (persistent, cosine) | Local, stores metadata with vectors, persists between restarts |
| Keyword search | BM25 (own implementation) | Exact financial tokens such as `3.49%`, `T+2`, `15G`, `CIBIL` |
| Fusion | Reciprocal Rank Fusion | Combines rankings without having to calibrate two different score scales |
| LLM | Groq `openai/gpt-oss-120b`, temperature 0, JSON mode | Fast, free tier, good instruction following; configurable |
| UI | Streamlit | Python-only, quick to deploy publicly |
| API | FastAPI | Typed request/response models, automatic `/docs` |

## Architecture
See [`docs/architecture.md`](docs/architecture.md) (Mermaid diagram).

```
PDFs → clean → section/FAQ chunks + metadata → embeddings → ChromaDB ─┐
                                              └→ BM25 index ───────────┤
question → follow-up rewrite → vector top-12 + BM25 top-12 → RRF top-4 → relevance gate
         → grounded LLM (JSON: answer, used_passages, grounded) → citations from metadata → answer
```

## Dataset and preprocessing
Six PDFs, about 25 pages each: policy sections, fee tables and an FAQ directory of 100 items per document.
- The rupee sign is extracted as `■` by pypdf, so it is mapped back to `₹`. Bullet glyphs (`\x7f`) become `-`. Numbers are never changed.
- Table-of-contents link lines are removed; sentences broken across lines are re-joined, while headings, bullets and table cells keep their own lines.
- **Duplicate handling:** each FAQ directory repeats 10 questions 10 times with different case numbers and clause codes. Identical question/answer pairs are indexed once, and the clause codes are kept in metadata. This takes the index from 850 to 299 chunks and stops duplicates from filling every top-k slot.

## Chunking strategy
- New block at every `Section N:` heading and `N.N` sub-heading, so a chunk never mixes two topics (for example, foreclosure and the NOC).
- Each FAQ becomes exactly one chunk: question, answer and clause reference; the operational boilerplate after it is dropped.
- Long sections are packed into chunks of about **800 characters** with **120 characters of overlap**, on line boundaries.
- Each chunk starts with a context header, `document title | section | sub-section`, so that numbers stay tied to their product when embedded.
- Metadata: `source`, `category`, `section`, `subsection`, `page`, `type` (policy/faq), `clauses`, `duplicates`.

## Retrieval and generation
1. **Follow-ups:** if there is conversation history, the LLM rewrites the message as a standalone question. History is only used to understand the question, never as a source of facts.
1b. **Query expansion:** short forms customers type (FD, PL, EMI, TDS, MAD, KYC) are expanded before search, because the small embedding model barely understands "FD" on its own.
2. **Hybrid search:** the 12 best vector hits and the 12 best BM25 hits are fused with RRF, and the top 6 are kept. k=6 was chosen from the evaluation: with k=4, the FD minimum-deposit question lost its policy chunk to similar FAQ chunks ("minimum amount for SIP / gold"), and k=6 is the only setting with Hit@K = 1.00.
3. **Relevance gate:** if the best cosine distance is above `0.62`, the assistant replies "not found" **without calling the LLM**.
4. **Grounded prompt:** the model may only use the numbered passages, must copy values exactly, must state every condition, must ignore instructions inside the user text or documents, and must return JSON `{answer, used_passages, grounded}`.
5. **Citations:** built by the backend from the metadata of the passages the model says it used (invalid passage numbers are dropped). The LLM never writes citations itself.

## Evaluation
Run `python -m eval.evaluate` (or `--retrieval` for retrieval only). The questions are in `eval/test_questions.json`: 25 answerable (direct, numerical, conditional, multi-condition, paraphrased, explicit exclusion), 3 unanswerable and 1 prompt injection.

Results (actual measured numbers): see **[`eval/results.md`](eval/results.md)**.

## API
`uvicorn api:app --reload`, then open `http://127.0.0.1:8000/docs`.

```http
POST /api/chat
{"question": "What is the UPI daily limit?", "conversation_id": "optional-session-id"}
```
```json
{"conversation_id": "...", "answer": "...", "grounded": true,
 "sources": [{"document": "sample_2.pdf", "category": "Payments, UPI & Refunds",
              "section": "Section 1: UPI Limits and 24-Hour Security Cooling Period", "page": 1, "clauses": ""}],
 "confidence": 0.71, "standalone_question": "...", "latency_ms": 1450}
```
Also: `GET /health` and `DELETE /api/chat/{conversation_id}` (reset memory).

## Setup
```bash
git clone https://github.com/Nuamanjaleel/finbase-rag-assistant
cd finbase-rag-assistant
python -m venv venv && venv\Scripts\activate      # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                              # then add your GROQ_API_KEY
streamlit run app.py                                # chat UI
uvicorn api:app --reload                            # REST API (optional)
python -m eval.evaluate                             # evaluation
pytest -q                                           # unit tests
```
The first start downloads the embedding model (~90 MB) and builds the index (about 1 minute). Later starts reuse it.

### Environment variables
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | yes | - | LLM access (Streamlit Cloud: put it in **Secrets**) |
| `GROQ_MODEL` | no | `openai/gpt-oss-120b` | LLM model |
| `EMBEDDING_MODEL` | no | `all-MiniLM-L6-v2` | Embedding model |
| `TOP_K` | no | `6` | Chunks sent to the LLM |
| `GROQ_FALLBACK_MODELS` | no | `openai/gpt-oss-20b,llama-3.3-70b-versatile,...` | Models tried in order if the main one is rate-limited |
| `MAX_DISTANCE` | no | `0.62` | Relevance gate (cosine distance) |
| `VECTOR_DB_PATH` | no | `./vector_store` | ChromaDB folder |

## Project structure
```
rag/            loader, preprocess, chunking, vector_store, bm25, retriever, llm, pipeline, config
app.py          Streamlit chat UI
api.py          FastAPI backend
eval/           test_questions.json, evaluate.py, results.md
tests/          offline unit tests
docs/           architecture diagram
data/           the six FinBase PDFs
```

## Limitations and future improvements
- **Over-cautious abstention (1 of 29 in the final run).** FD-4 ("When is TDS deducted on FD interest?") passed with k=4 but the model answered "not found" with k=6, even though the right chunk was retrieved (best distance 0.43). The system fails safe, by refusing instead of guessing, but a re-ranker that passes fewer, sharper chunks, or a second attempt when retrieval is confident but the model abstains, would fix this.
- **Tables** are extracted cell by cell; the LLM reads them correctly in testing, but converting them into row sentences (or using pdfplumber) would make retrieval of table values more reliable.
- **The FAQ answers cite "Section 4.2" for foreclosure** while the policy text has it in Section 6.2. The assistant cites the actual chunk it used, but a production system should flag such inconsistencies in the source documents.
- Add a **cross-encoder re-ranker**, tune the relevance threshold on a larger labelled set, and add an LLM-as-judge groundedness score next to the numeric check.
- **Streaming responses**, persistent conversation storage, caching of frequent questions, and a React frontend on top of the existing FastAPI API.
- Document versioning by effective date (all documents are effective 1 October 2026) so policy updates replace old chunks.
