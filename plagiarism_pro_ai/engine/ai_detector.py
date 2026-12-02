"""Heuristic AI-text detector based on stylometry (no external model needed).
NOT proof of AI authorship; use as a signal only."""
import math, re, statistics
from .preprocess import split_sentences, tokenize

TRANSITIONS = {"moreover", "furthermore", "additionally", "consequently", "therefore",
               "overall", "in conclusion", "in summary", "notably", "importantly",
               "ultimately", "however", "thus", "delve", "crucial", "pivotal",
               "landscape", "leverage", "robust", "seamless", "comprehensive"}

def _sigmoid(x): return 1 / (1 + math.exp(-x))

def features(text: str):
    sents = split_sentences(text)
    toks = tokenize(text)
    if len(toks) < 40 or len(sents) < 3:
        return None
    lens = [len(tokenize(s)) for s in sents]
    mean, sd = statistics.mean(lens), statistics.pstdev(lens)
    burst = sd / mean if mean else 0                      # humans vary more
    ttr = len(set(toks)) / len(toks)                      # lexical diversity
    tri = [tuple(toks[i:i+3]) for i in range(len(toks) - 2)]
    rep = 1 - len(set(tri)) / len(tri) if tri else 0      # repeated trigrams
    low = text.lower()
    trans = sum(low.count(t) for t in TRANSITIONS) / len(sents)
    contractions = len(re.findall(r"\b\w+'(s|t|re|ve|ll|d|m)\b", low)) / len(toks)
    return {"burstiness": burst, "ttr": ttr, "repetition": rep,
            "transition_density": trans, "contraction_rate": contractions,
            "avg_sentence_len": mean}

def ai_probability(text: str):
    f = features(text)
    if f is None:
        return None, {}
    z = (-1.0
         + 3.0 * (0.55 - f["burstiness"])        # low burstiness -> AI-like
         + 2.5 * (0.60 - f["ttr"])               # low diversity  -> AI-like
         + 4.0 * f["repetition"]
         + 1.2 * f["transition_density"]
         - 12.0 * f["contraction_rate"]          # contractions -> human-like
         + 0.04 * (f["avg_sentence_len"] - 18))
    return round(100 * _sigmoid(z), 1), f

def label(p):
    if p is None: return "Text too short (need 40+ words, 3+ sentences)"
    if p >= 70: return "Likely AI-generated"
    if p >= 40: return "Mixed / uncertain"
    return "Likely human-written"
