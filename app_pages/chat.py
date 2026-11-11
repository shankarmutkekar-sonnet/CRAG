import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crag import config  # noqa: E402

MODES = {
    "Adaptive CRAG (new)": "adaptive",
    "Hybrid + CRAG": "hybrid_crag",
    "Hybrid only": "hybrid",
    "Dense + reranker (old project)": "dense_rerank",
    "Dense only": "dense",
}
GRADE_BADGE = {"relevant": ":green-badge[relevant]", "partial": ":orange-badge[partial]", "": ""}
SUGGESTIONS = {
    ":blue[:material/bolt:] What is the core idea of LoRA?": "What is the core idea of LoRA?",
    ":green[:material/compare_arrows:] LoRA vs QLoRA": "Compare LoRA and QLoRA.",
    ":violet[:material/hub:] RAG ordering": "How could the findings of Lost in the Middle affect how a RAG system should order retrieved passages?",
    ":gray[:material/block:] Out of scope": "What is the capital of France?",
}


@st.cache_resource(show_spinner="Loading models and index…")
def load_pipeline():
    from crag.pipeline import CRAGPipeline
    return CRAGPipeline()


def sources_payload(state):
    return [
        {"n": i, "cite": d.cite(), "grade": d.grade, "text": d.evidence or d.text}
        for i, d in enumerate(state.get("context", []), 1)
    ]


def render_meta(msg):
    if msg.get("trace"):
        with st.expander("Pipeline trace", icon=":material/account_tree:"):
            for line in msg["trace"]:
                st.markdown(f"- {line}")
    if msg.get("sources"):
        with st.expander(f"Sources ({len(msg['sources'])})", icon=":material/source:"):
            for s in msg["sources"]:
                st.markdown(f"**[{s['n']}]** {s['cite']} {GRADE_BADGE.get(s['grade'], '')}")
                st.caption(s["text"])
    f = msg.get("faithfulness")
    if f is not None:
        color = "green" if f >= 0.85 else "orange" if f >= 0.6 else "red"
        st.badge(f"Grounded {f:.0%}", icon=":material/verified:", color=color)
        for c in msg.get("unsupported", []):
            st.caption(f":red[:material/warning:] Unsupported claim: {c}")


# ---- preconditions ----------------------------------------------------------
if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("`ANTHROPIC_API_KEY` is not set. Copy `.env.example` to `.env` and add your key.", icon=":material/key:")
    st.stop()
if not config.BM25_PATH.exists():
    st.warning("The index has not been built yet. Run `python -m crag.ingest --reset` first.", icon=":material/database:")
    st.stop()

pipe = load_pipeline()

# ---- sidebar ----------------------------------------------------------------
with st.sidebar:
    st.subheader("Pipeline")
    mode_label = st.selectbox("Mode", list(MODES), help="Pick a pipeline to compare answers across strategies.")
    mode = MODES[mode_label]
    litm = st.toggle("Lost-in-the-Middle ordering", value=True,
                     help="Place the strongest passages at the start and end of the prompt.")
    st.divider()
    st.caption(f"{len(pipe.retriever.papers)} papers · {len(pipe.retriever.ids)} chunks")
    if st.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    with st.expander("Papers in corpus"):
        for p in pipe.retriever.papers:
            st.caption(p)

# ---- chat -------------------------------------------------------------------
st.title("Adaptive Corrective RAG")
st.caption("Hybrid retrieval (dense + BM25) · self-correcting · grounded in 20 research papers · Claude")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_meta(msg)

prompt = st.chat_input("Ask about the papers…", submit_mode="disable")

if not st.session_state.messages and not prompt:
    picked = st.pills("Try asking", list(SUGGESTIONS), label_visibility="collapsed")
    if picked:
        prompt = SUGGESTIONS[picked]

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        state = {}
        with st.status("Retrieving and checking evidence…", expanded=True) as status:
            for _node, upd, state in pipe.prepare(prompt, mode=mode, litm=litm):
                for line in upd.get("trace", []):
                    st.markdown(f"- {line}")
            status.update(label="Evidence ready", state="complete", expanded=False)

        answer = st.write_stream(pipe.generate_stream(prompt, state))

        g = {"faithfulness": None, "unsupported": []}
        if mode in ("hybrid_crag", "adaptive"):
            with st.spinner("Verifying claims against sources…"):
                g = pipe.ground(answer, state)

        msg = {"role": "assistant", "content": answer, "trace": state.get("trace", []),
               "sources": sources_payload(state), **g}
        render_meta(msg)
    st.session_state.messages.append(msg)
