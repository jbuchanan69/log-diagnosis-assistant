# Log / Error Diagnosis Assistant

## Problem

Engineers regularly hit errors they've seen before (or that someone on
their team has) but can't immediately recall the cause or fix. This tool
demonstrates how Retrieval-Augmented Generation (RAG) can ground an LLM's
diagnosis in a curated knowledge base of past error cases, rather than
relying purely on the model's parametric memory.

## Solution

Paste a stack trace or log snippet into the app. It:

1. Embeds the snippet and retrieves the most similar past error cases from
   a vector store (Chroma) built from a curated knowledge base.
2. Passes the snippet plus the retrieved cases to an LLM, prompted to
   produce a structured diagnosis (root cause, fix suggestion, confidence,
   reasoning) grounded in that retrieved context.
3. Displays the diagnosis alongside the specific past cases used as
   evidence, so the user can judge whether the retrieval was actually
   relevant.

## AI capabilities used

- **Retrieval-Augmented Generation (RAG)**: OpenAI embeddings (`text-embedding-3-small`)
  + Chroma vector store over a synthetic knowledge base of 15 common error
  patterns (`data/error_kb.json`), covering Python, JavaScript, SQL,
  networking, and auth errors.
- **Prompt engineering**: prompt templates isolated in `prompts.py`,
  with explicit confidence-banding rules — the model is instructed to score
  0.0–0.4 when retrieved cases are irrelevant, not to let general knowledge
  inflate confidence.
- **Structured outputs**: LangChain's `with_structured_output` bound to a
  Pydantic schema (`Diagnosis` in `rag_chain.py`) so every response returns
  predictable fields (root cause, fix suggestion, confidence, reasoning),
  not free text.
- **Evaluation**: `eval.py` runs 10 hardcoded log snippets through the full
  pipeline and scores (a) retrieval accuracy — did the expected KB entry
  appear in the top-3 retrieved cases? — and (b) a keyword-match proxy for
  answer quality. Results are saved to `eval_results.json`. Current scores:
  retrieval 10/10, keyword match 10/10.
- **Observability**: LangSmith tracing via `@traceable` on the `diagnose`
  function. When `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are
  set, every run is captured at smith.langchain.com with latency, token
  usage, inputs, and outputs visible per call.

## Project structure

```
log-diagnosis-assistant/
├── app.py              # Streamlit UI
├── rag_chain.py        # Retrieval + structured diagnosis chain
├── prompts.py          # Prompt templates (prompt engineering artifact)
├── ingest.py           # Embeds KB entries, builds/persists Chroma store
├── eval.py             # Evaluation harness, outputs eval_results.json
├── data/error_kb.json  # Synthetic knowledge base (15 entries)
├── eval_results.json   # Latest eval run output
├── requirements.txt
└── .env.example
```

## Setup

```bash
cd log-diagnosis-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Set required environment variables:

```bash
export OPENAI_API_KEY=your-key-here

# Optional — enables LangSmith observability tracing
export LANGCHAIN_API_KEY=your-langsmith-key
export LANGCHAIN_TRACING_V2=true
```

Build the vector store and launch the app:

```bash
python ingest.py      # run once; re-run if data/error_kb.json changes
streamlit run app.py
```

To run the evaluation harness:

```bash
python eval.py        # results saved to eval_results.json
```

## Knowledge base

`data/error_kb.json` contains 15 synthetic error cases across Python,
JavaScript, SQL, networking, and auth. Each entry includes an error
signature, description, root cause, fix, and tags. `ingest.py` embeds
these entries and stores them in a local Chroma vector store (`chroma_db/`).

## Limitations

- The knowledge base is synthetic and intentionally small (15 entries) for
  demo purposes; a production version would need a much larger, continuously
  updated KB (e.g., real incident postmortems, internal runbooks).
- The eval harness uses a keyword-match proxy for answer quality rather than
  a rigorous LLM-as-judge or human-graded rubric.
- Confidence scores are self-reported by the LLM against the retrieved
  context, not independently calibrated.
- No authentication, rate limiting, or persistence of user query history.

## Future improvements

- Swap the keyword-match eval for an LLM-as-judge scoring rubric for more
  rigorous answer quality measurement.
- Let users submit resolved incidents back into the KB, turning it into a
  growing, self-improving knowledge base.
- Support multi-turn follow-up questions about a diagnosis.
