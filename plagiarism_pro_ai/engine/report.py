import html
from .preprocess import split_sentences

def highlight(query: str, matched: set) -> str:
    out = []
    for s in split_sentences(query):
        e = html.escape(s)
        out.append(f"<mark style='background:#ffd1d1;padding:2px 4px;border-radius:4px'>{e}</mark>"
                   if s in matched else e)
    return "<div style='line-height:1.8'>" + " ".join(out) + "</div>"

def html_report(result: dict, ai_score, ai_label: str, query: str) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(r['source'])}</td><td>{r['score']}%</td>"
        f"<td>{r['ngram_overlap']}%</td><td>{r['cosine']}%</td><td>{r['matched_sentences']}</td></tr>"
        for r in result["sources"])
    ai = f"{ai_score}% - {ai_label}" if ai_score is not None else ai_label
    return f"""<html><head><meta charset='utf-8'><title>Plagiarism Pro AI Report</title>
<style>body{{font-family:Arial;max-width:900px;margin:30px auto}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:8px;text-align:left}}th{{background:#f0f0f0}}</style></head><body>
<h1>Plagiarism Pro AI - Report</h1>
<h2>Overall similarity: {result['overall']}%</h2><h3>AI-writing signal: {ai}</h3>
<table><tr><th>Source</th><th>Score</th><th>N-gram overlap</th><th>Cosine</th><th>Matched sentences</th></tr>{rows}</table>
<h3>Highlighted text</h3>{highlight(query, result['matched'])}</body></html>"""
