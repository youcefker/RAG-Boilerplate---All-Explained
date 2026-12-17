"""Central configuration, read from environment variables (or a .env file)."""
import os

try:  # optional: load a .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# PostgreSQL connection string. Matches docker-compose.yml by default.
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")

# Embeddings: "sentence-transformers" (real semantic model) or "hash" (offline fallback, for testing only).
EMBEDDER = os.getenv("EMBEDDER", "sentence-transformers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))  # must match the model output size

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))        # characters per chunk (target)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))   # characters shared by consecutive chunks

# Generation: "anthropic", "openai", "local" (Hugging Face model on your machine)
# or "none" (extractive answer, no LLM needed)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
