"""Plagiarism engine: TF-IDF cosine + n-gram containment + sentence matching."""
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .preprocess import split_sentences, tokenize

def shingles(tokens, n=5):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

def containment(query_tokens, doc_tokens, n=5):
    """Share of the query's n-grams that also appear in the source."""
    q, d = shingles(query_tokens, n), shingles(doc_tokens, n)
    return len(q & d) / len(q) if q else 0.0

def tfidf_cosine(query, docs):
    if not docs:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    mat = vec.fit_transform([query] + docs)
    return cosine_similarity(mat[0:1], mat[1:])[0].tolist()

def sentence_matches(query, doc, threshold=0.80):
    """Return list of (query_sentence, source_sentence, ratio) above threshold."""
    q_sents, d_sents = split_sentences(query), split_sentences(doc)
    d_sets = [(s, set(tokenize(s))) for s in d_sents]
    out = []
    for qs in q_sents:
        qset = set(tokenize(qs))
        best, best_s = 0.0, None
        for ds, dset in d_sets:
            if not qset or not dset:
                continue
            if len(qset & dset) / max(len(qset | dset), 1) < 0.35:   # cheap prefilter
                continue
            r = SequenceMatcher(None, qs.lower(), ds.lower()).ratio()
            if r > best:
                best, best_s = r, ds
        if best >= threshold:
            out.append((qs, best_s, round(best, 3)))
    return out

def check(query: str, sources: dict, ngram=5, sent_threshold=0.80):
    """sources: {name: text}. Returns overall score (0-100) and per-source details."""
    names, texts = list(sources.keys()), list(sources.values())
    q_tokens = tokenize(query)
    q_sents = split_sentences(query)
    cos = tfidf_cosine(query, texts)
    results, all_matched = [], set()
    for i, name in enumerate(names):
        cont = containment(q_tokens, tokenize(texts[i]), ngram)
        matches = sentence_matches(query, texts[i], sent_threshold)
        frac = len(matches) / len(q_sents) if q_sents else 0
        score = 100 * (0.45 * cont + 0.25 * cos[i] + 0.30 * frac)
        for m in matches:
            all_matched.add(m[0])
        results.append({"source": name, "score": round(score, 1),
                        "ngram_overlap": round(100 * cont, 1),
                        "cosine": round(100 * cos[i], 1),
                        "matched_sentences": len(matches), "matches": matches})
    results.sort(key=lambda r: r["score"], reverse=True)
    overall = 100 * len(all_matched) / len(q_sents) if q_sents else 0
    top = results[0]["score"] if results else 0
    return {"overall": round(max(overall, top), 1), "matched": all_matched,
            "total_sentences": len(q_sents), "sources": results}
