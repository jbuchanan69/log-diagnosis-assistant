"""
rag_chain.py

Core RAG pipeline: embed the user's log snippet, retrieve similar past
error cases from Chroma, and ask the LLM to produce a structured
diagnosis grounded in those retrieved cases.
"""

import os
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import traceable
from pydantic import BaseModel, Field

from prompts import DIAGNOSIS_PROMPT

PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "error_kb"


class SimilarCase(BaseModel):
    id: str
    error_signature: str


class Diagnosis(BaseModel):
    """Structured output schema for a single diagnosis result."""

    root_cause: str = Field(
        description="The most likely root cause of the error, in 1-2 sentences."
    )
    fix_suggestion: str = Field(
        description="A concrete, actionable suggestion for fixing the issue."
    )
    confidence: float = Field(
        description="Confidence in this diagnosis from 0.0 to 1.0, based on "
        "how well the retrieved cases match the user's snippet."
    )
    reasoning: str = Field(
        description="Brief explanation of why this diagnosis was chosen, "
        "referencing the retrieved cases where relevant."
    )


class DiagnosisResult(BaseModel):
    diagnosis: Diagnosis
    similar_cases: list[SimilarCase]


def get_vectorstore() -> Chroma:
    if not PERSIST_DIR.exists():
        raise RuntimeError(
            f"No vector store found at {PERSIST_DIR}. Run `python ingest.py` first."
        )
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )


def format_retrieved_context(docs) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        blocks.append(
            f"[Case {i}] id={meta['id']} | {meta['error_signature']}\n"
            f"Known root cause: {meta['root_cause']}\n"
            f"Known fix: {meta['fix']}"
        )
    return "\n\n".join(blocks)


@traceable(name="log-diagnosis")
def diagnose(user_log: str, k: int = 3, model: str = "gpt-4o-mini") -> DiagnosisResult:
    """
    Run the full RAG pipeline for a single user-submitted log snippet.
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    vectorstore = get_vectorstore()
    retrieved_docs = vectorstore.similarity_search(user_log, k=k)

    retrieved_context = format_retrieved_context(retrieved_docs)

    llm = ChatOpenAI(model=model, temperature=0)
    structured_llm = llm.with_structured_output(Diagnosis)

    chain = DIAGNOSIS_PROMPT | structured_llm

    diagnosis: Diagnosis = chain.invoke(
        {"user_log": user_log, "retrieved_context": retrieved_context}
    )

    similar_cases = [
        SimilarCase(id=doc.metadata["id"], error_signature=doc.metadata["error_signature"])
        for doc in retrieved_docs
    ]

    return DiagnosisResult(diagnosis=diagnosis, similar_cases=similar_cases)
