"""
app.py

Streamlit UI for the Log/Error Diagnosis Assistant.

Run with:
    streamlit run app.py
"""

import streamlit as st

from rag_chain import diagnose

st.set_page_config(page_title="Log Diagnosis Assistant", page_icon="🛠️")

st.title("🛠️ Log / Error Diagnosis Assistant")
st.caption(
    "Paste a stack trace or log snippet. The app retrieves similar past "
    "error cases from a knowledge base (RAG) and returns a structured "
    "diagnosis grounded in those cases."
)

with st.form("diagnose_form"):
    user_log = st.text_area(
        "Log / error snippet",
        height=200,
        placeholder="e.g. AttributeError: 'NoneType' object has no attribute 'strip'",
    )
    k = st.slider("Number of similar cases to retrieve", min_value=1, max_value=5, value=3)
    submitted = st.form_submit_button("Diagnose")

if submitted:
    if not user_log.strip():
        st.warning("Paste a log snippet first.")
    else:
        with st.spinner("Retrieving similar cases and diagnosing..."):
            try:
                result = diagnose(user_log, k=k)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

        d = result.diagnosis

        st.subheader("Diagnosis")
        st.metric("Confidence", f"{d.confidence:.0%}")
        st.markdown(f"**Root cause:** {d.root_cause}")
        st.markdown(f"**Suggested fix:** {d.fix_suggestion}")
        st.markdown(f"**Reasoning:** {d.reasoning}")

        st.subheader("Similar past cases used (retrieved evidence)")
        for case in result.similar_cases:
            st.markdown(f"- `{case.id}` — {case.error_signature}")

        with st.expander("Raw structured output (JSON)"):
            st.json(result.model_dump())

st.divider()
st.caption(
    "Knowledge base: synthetic set of common error patterns "
    "(see data/error_kb.json). Built with LangChain + Chroma + OpenAI."
)
