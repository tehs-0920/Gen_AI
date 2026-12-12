
"""
Shared settings for all experiments (Exp 14 - 17).
Every experiment script does: from config import ...
"""

import json
import os
from pathlib import Path

import certifi
from dotenv import load_dotenv

COMMON_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------
# 1. Secrets and connection strings from common/.env
# ---------------------------------------------------------------

load_dotenv(
    COMMON_DIR / ".env",
    override=True,
    encoding="utf-8-sig"
)

MONGODB_URI = os.getenv("MONGODB_URI") or "mongodb://localhost:27017"

DB_NAME = "hr_rag"
CHUNKS_COLLECTION = "chunks"
CONVERSATIONS_COLLECTION = "conversations"

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
CHAT_MODEL = (os.getenv("MODEL") or "gemini-3.5-flash-lite").strip()

# ---------------------------------------------------------------
# 2. Folders
# ---------------------------------------------------------------

DOCS_DIR = COMMON_DIR / "documents"
CHROMA_DIR = COMMON_DIR / "chroma_db"
CHROMA_COLLECTION = "hr_chunks"

# ---------------------------------------------------------------
# 3. Embedding model
# ---------------------------------------------------------------

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------
# 4. Chunking and retrieval settings
# ---------------------------------------------------------------

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 4

DECISION_FILE = COMMON_DIR / "decision.json"

if DECISION_FILE.exists():
    _d = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    CHUNK_SIZE = _d.get("chunk_size", CHUNK_SIZE)
    CHUNK_OVERLAP = _d.get("chunk_overlap", CHUNK_OVERLAP)
    TOP_K = _d.get("k", TOP_K)

MIN_SCORE = 0.30

# ---------------------------------------------------------------
# 5. MongoDB connection
# ---------------------------------------------------------------

def get_db():
    from pymongo import MongoClient

    client = MongoClient(
        MONGODB_URI,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=15000
    )

    try:
        client.admin.command("ping")
        print("MongoDB Atlas connected successfully!")

    except Exception as e:
        client.close()

        raise SystemExit(
            f"\nCannot connect to MongoDB at: {MONGODB_URI.split('@')[-1]}\n"
            f"Reason: {e}\n"
            "Check your MongoDB URI, Atlas Network Access, and SSL certificates.\n"
        )

    return client[DB_NAME]
