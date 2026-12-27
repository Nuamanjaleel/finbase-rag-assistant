"""Central configuration. Values can be overridden with environment variables."""
import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VECTOR_DIR = Path(os.getenv("VECTOR_DB_PATH", ROOT / "vector_store"))

# Product category for each knowledge-base file (used as metadata and in citations)
CATEGORIES = {
    "sample_1.pdf": ("fixed_deposits_wealth", "Fixed Deposits & Wealth"),
    "sample_2.pdf": ("payments_upi", "Payments, UPI & Refunds"),
    "sample_3.pdf": ("credit_cards", "Credit Cards"),
    "sample_4.pdf": ("savings_banking", "Savings Accounts & Banking"),
    "sample_5.pdf": ("personal_loans", "Personal Loans"),
    "sample_6.pdf": ("kyc_security", "KYC, Compliance & Security"),
}

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))       # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))  # characters

# Embeddings / vector store
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
COLLECTION = "finbase_kb"

# Retrieval
TOP_K = int(os.getenv("TOP_K", 6))   # chosen from eval: hybrid k=6 gives Hit@K 1.00
CANDIDATES = 12                 # candidates taken from each retriever before fusion
RRF_K = 60                      # reciprocal-rank-fusion constant
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", 0.62))  # cosine distance gate for the best vector hit

# LLM
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# Tried in order when the main model hits the Groq free-tier rate limit.
# Each Groq model has its own separate limit, so one of them is almost always free.
GROQ_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GROQ_FALLBACK_MODELS",
    "openai/gpt-oss-20b,llama-3.3-70b-versatile,llama-3.1-8b-instant,meta-llama/llama-4-scout-17b-16e-instruct",
).split(",") if m.strip()]
HISTORY_TURNS = 3               # previous Q/A pairs used to rewrite follow-up questions
