"""Offline unit tests (no LLM, no embeddings): extraction, cleaning, chunking, BM25.
Run: pytest -q"""
from rag.bm25 import BM25
from rag.chunking import chunk_all
from rag.loader import load_all
from rag.preprocess import clean_line, clean_page

PAGES = load_all()
CHUNKS = chunk_all(PAGES)


def test_all_six_pdfs_loaded():
    assert {p["source"] for p in PAGES} == {f"sample_{i}.pdf" for i in range(1, 7)}


def test_rupee_symbol_restored_and_numbers_kept():
    assert clean_line("Minimum ■1,000 at 3.49% per month") == "Minimum ₹1,000 at 3.49% per month"


def test_table_of_contents_removed():
    assert clean_page("\x7f [Section 2: Policy Clause 2](#section-2)\nReal text.") == ["Real text."]


def test_every_chunk_has_source_metadata():
    for c in CHUNKS:
        m = c["metadata"]
        assert m["source"] and m["section"] and m["page"] >= 1 and m["category"]


def test_duplicate_faqs_collapsed():
    faqs = [c for c in CHUNKS if c["metadata"]["type"] == "faq"]
    assert len(faqs) == 60                      # 10 unique FAQs per document instead of 100
    assert all(c["metadata"]["duplicates"] == 9 for c in faqs)


def test_foreclosure_policy_chunk_is_intact():
    texts = [c["text"] for c in CHUNKS if c["metadata"]["source"] == "sample_5.pdf"]
    assert any("3% of the outstanding principal" in t and "24 months" in t for t in texts)


def test_bm25_finds_exact_financial_terms():
    bm = BM25([c["text"] for c in CHUNKS])
    best = CHUNKS[bm.top("interest on unpaid credit card balance 3.49% per month", 1)[0][0]]
    assert best["metadata"]["source"] == "sample_3.pdf"


def test_query_expansion_handles_abbreviations():
    from rag.retriever import expand_query
    q = expand_query("What is the minimum amount to open an FD?")
    assert "fixed deposit" in q and q.startswith("What is the minimum amount to open an FD?")
    assert expand_query("How do refunds work?") == "How do refunds work?"
