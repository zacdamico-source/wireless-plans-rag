"""Wireless plans assistant: the milestone 8 demo.

    streamlit run app/streamlit_app.py

On a laptop with Ollama running (ollama pull qwen2.5:7b), the local model writes a cited answer
from the sources. Without it, for example on a hosted copy, the page shows the sources and
price tables only. See README "Demo app" for setup. The logic lives in src/wireless_rag/demo.py.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wireless_rag import config  # noqa: E402
from wireless_rag import demo  # noqa: E402
from wireless_rag.answer import is_refusal  # noqa: E402

st.set_page_config(page_title="Wireless plans assistant", page_icon=":material/cell_tower:", layout="wide")


@st.cache_resource(show_spinner="Loading the search index...")
def search_engine():
    return demo.find_search_engine()


@st.cache_data(ttl=10, show_spinner=False)
def model_status(model, sources_only):
    return demo.ollama_status(model)  # sources_only is in the key so the cache follows the setting


def as_of_text():
    y, m, d = config.DATA_AS_OF.split("-")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    return f"{int(d)} {months[int(m) - 1]} {y}"


# ---------- sidebar ----------

engine = search_engine()
model_ready, model_msg = model_status(config.ANSWER_MODEL, demo.sources_only())

with st.sidebar:
    st.header("How it answers")
    write_answers = st.toggle("Write answers with the local model", value=model_ready, disabled=not model_ready,
                              help=f"Uses {config.ANSWER_MODEL} through Ollama on this machine.")
    write_answers = write_answers and model_ready  # never on in a sources-only copy
    st.caption(model_msg)
    st.caption(f"{engine.label}. {engine.note}".strip())

    st.header("Filters")
    st.caption("These fill in only what your question leaves out.")
    carriers = st.multiselect("Carrier", demo.carrier_names())
    plan_type = st.radio("Plan type", list(demo.PLAN_TYPES), horizontal=True)
    lines = st.selectbox("Lines", ["Any", 1, 2, 3, 4, 5, 6])
    autopay = st.radio("AutoPay", ["Any", "On", "Off"], horizontal=True)
    settings = demo.Settings(
        carriers=carriers, plan_type=plan_type,
        lines=None if lines == "Any" else int(lines),
        autopay={"Any": None, "On": True, "Off": False}[autopay],
    )

    if st.button("Clear chat", width="stretch"):
        st.session_state.turns = []


# ---------- main page ----------

st.title("Wireless plans assistant")
st.write("Ask about US phone plans, phones and bill terms. Every figure traces back to a carrier page.")
st.info(f"Prices as of {as_of_text()}, from the carriers' own pages. Check with the carrier before buying. "
        "Not affiliated with any carrier.", icon=":material/calendar_today:")

st.session_state.setdefault("turns", [])

st.write("Try one:")
cols = st.columns(len(demo.EXAMPLES))
clicked = None
for i, (col, q) in enumerate(zip(cols, demo.EXAMPLES)):
    if col.button(q, key=f"example_{i}", width="stretch"):
        clicked = q


def show_sources(res, expanded):
    cited = set(res.answer.cited) if res.answer else set()
    with st.expander(f"Sources ({len(res.sources)})", expanded=expanded):
        for s in res.sources:
            mark = " (cited)" if s.n in cited else ""
            links = ", ".join(f"[{u.split('//')[-1].split('/')[0]}]({u})" if u.startswith("http") else u
                              for u in s.urls if u)
            st.markdown(f"**[{s.n}] {s.label}**{mark}  \nChecked {s.date_checked or 'n/a'}"
                        + (f" · {links}" if links else ""))
            hit = next(h for h in res.hits if h.id == s.id)
            st.code(hit.text.strip(), language=None, wrap_lines=True)


def show_result(res):
    route_label = demo.ROUTE_LABELS.get(res.route.kind, res.route.kind)
    meta = [f"Path: {route_label}"]
    if res.search_ran:
        meta.append(f"Search filters: {res.search_filters}")
    if not res.settings.is_empty():
        meta.append(f"Sidebar: {res.settings.describe()}")
    st.caption(" · ".join(meta))

    if res.answer:
        st.markdown(res.answer.text)
        if res.answer.set_reply:
            st.caption("This topic isn't in the data, so this is the set reply. The model wasn't asked.")
        else:
            if is_refusal(res.answer.text) and not res.answer.cited:
                st.caption("The sources below don't answer this, so the model said so instead of guessing.")
            st.caption(f"Written by {res.answer.model} in {res.answer.seconds:.1f}s from the sources below.")
    elif res.answer_error:
        st.warning(f"The local model didn't answer: {res.answer_error}")
    else:
        st.markdown("**Sources only.** No model writes an answer here; these are the sources and figures "
                    "it would answer from.")

    price = res.price
    if price is not None:
        st.markdown("**Price math** (worked out from the carriers' price tables)")
        st.write(price.summary)
        rows = res.price_rows()
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"Source": st.column_config.LinkColumn("Source")})

    if res.sources:
        show_sources(res, expanded=res.answer is None)
    else:
        st.write("Nothing in the data matched this question.")


for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.write(turn.question)
    with st.chat_message("assistant"):
        show_result(turn)

question = st.chat_input("Ask about a plan, a phone or a term") or clicked
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Writing the answer..." if write_answers else "Finding sources..."):
            res = demo.run(question, settings, engine,
                           answer_backend="ollama" if write_answers else None,
                           answer_model=config.ANSWER_MODEL)
        show_result(res)
    st.session_state.turns.append(res)
