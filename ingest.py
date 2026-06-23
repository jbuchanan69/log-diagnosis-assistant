"""
ingest.py

Loads the synthetic error knowledge base (data/error_kb.json), embeds each
entry, and persists it to a local Chroma vector store. Run this once
(and again any time the KB content changes) before launching app.py.

Usage:
    python ingest.py
"""

import json
import os
from pathlib import Path

from langchain.docstore.document import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

DATA_PATH = Path(__file__).parent / "data" / "error_kb.json"
PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "error_kb"


def load_kb_entries() -> list[dict]:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def entry_to_document(entry: dict) -> Document:
    """
    Build the text that gets embedded. We embed a combination of the
    error signature + description + tags so retrieval can match on
    surface-level error text (what a user pastes) as well as conceptual
    similarity (what the error is actually about).
    """
    content = (
        f"Error signature: {entry['error_signature']}\n"
        f"Language: {entry['language']}\n"
        f"Description: {entry['description']}\n"
        f"Tags: {', '.join(entry.get('tags', []))}"
    )
    return Document(
        page_content=content,
        metadata={
            "id": entry["id"],
            "language": entry["language"],
            "error_signature": entry["error_signature"],
            "root_cause": entry["root_cause"],
            "fix": entry["fix"],
        },
    )


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    entries = load_kb_entries()
    documents = [entry_to_document(e) for e in entries]

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )

    print(f"Ingested {len(documents)} KB entries into {PERSIST_DIR}")


if __name__ == "__main__":
    main()
