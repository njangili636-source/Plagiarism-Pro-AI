# Plagiarism Pro AI

Plagiarism checker + AI-writing signal, built with Python and Streamlit.

## Features
- Overall similarity score with per-source breakdown
- TF-IDF cosine similarity, 5-gram containment, fuzzy sentence matching
- Highlighted copied sentences + side-by-side matches
- Heuristic AI-text detector (burstiness, lexical diversity, repetition, transition words)
- Upload TXT / PDF / DOCX, custom reference documents, downloadable HTML report

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Add more `.txt` reference files to `corpus/` to widen the database.

## Test
```
pip install pytest
pytest tests
```

## How scoring works
`score = 0.45*n-gram containment + 0.25*TF-IDF cosine + 0.30*matched-sentence fraction`

## Limitations
- Compares only against your local corpus/uploaded files (no live web search).
- The AI detector is heuristic; it can be wrong. Never use it as sole evidence.

## Ideas to extend
Web search API sources, sentence-transformer embeddings, perplexity with GPT-2, database of past submissions, user login.

## Web version (no install)
Open `web/index.html` in any browser. It runs fully offline in JavaScript with the same checks.
