import pandas as pd
import streamlit as st
from engine.similarity import check
from engine.ai_detector import ai_probability, label
from engine.report import highlight, html_report
from engine.io_utils import read_file, load_corpus

st.set_page_config(page_title="Plagiarism Pro AI", page_icon="🛡️", layout="wide")
st.title("🛡️ Plagiarism Pro AI")
st.caption("Plagiarism detection (TF-IDF + n-gram + sentence matching) with an AI-writing signal.")

with st.sidebar:
    st.header("Settings")
    ngram = st.slider("N-gram size", 3, 8, 5)
    thr = st.slider("Sentence match threshold", 0.5, 1.0, 0.80, 0.05)
    use_corpus = st.checkbox("Use built-in corpus folder", True)
    refs = st.file_uploader("Extra reference documents", type=["txt", "pdf", "docx"],
                            accept_multiple_files=True)

tab1, tab2 = st.tabs(["Paste text", "Upload file"])
query = ""
with tab1:
    query = st.text_area("Paste the text to check", height=250)
with tab2:
    f = st.file_uploader("Document to check", type=["txt", "pdf", "docx"], key="main")
    if f:
        query = read_file(f)
        st.success(f"Loaded {f.name} ({len(query.split())} words)")

if st.button("Analyze", type="primary"):
    sources = load_corpus() if use_corpus else {}
    for r in refs or []:
        sources[r.name] = read_file(r)
    if len(query.split()) < 15:
        st.warning("Please provide at least 15 words.")
    elif not sources:
        st.warning("No reference sources. Add files to corpus/ or upload references.")
    else:
        res = check(query, sources, ngram, thr)
        ai, feats = ai_probability(query)
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall similarity", f"{res['overall']}%")
        c2.metric("Matched sentences", f"{len(res['matched'])}/{res['total_sentences']}")
        c3.metric("AI-writing signal", f"{ai}%" if ai is not None else "n/a", label(ai))
        st.subheader("Sources")
        st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k != "matches"}
                                   for r in res["sources"]]), use_container_width=True)
        st.subheader("Highlighted text")
        st.markdown(highlight(query, res["matched"]), unsafe_allow_html=True)
        for r in res["sources"]:
            if r["matches"]:
                with st.expander(f"Matches from {r['source']}"):
                    for q, s, ratio in r["matches"]:
                        st.markdown(f"**Yours:** {q}\n\n**Source:** {s}\n\n`similarity {ratio}`")
        if feats:
            with st.expander("AI-detector features"):
                st.json({k: round(v, 3) for k, v in feats.items()})
        st.download_button("Download HTML report", html_report(res, ai, label(ai), query),
                           "plagiarism_report.html", "text/html")
        st.info("The AI signal is a stylometric heuristic, not proof. Always review manually.")
