import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from engine.similarity import check
from engine.ai_detector import ai_probability
from engine.io_utils import load_corpus

CORPUS = os.path.join(HERE, "..", "corpus")

def test_copy_detected():
    r = check("Photosynthesis is the process by which green plants convert light energy into chemical energy. "
              "It takes place in the chloroplasts, where chlorophyll absorbs sunlight. "
              "My dog likes long walks every evening.", load_corpus(CORPUS))
    assert r["overall"] > 50 and r["sources"][0]["source"] == "photosynthesis.txt"

def test_original_low():
    r = check("I spent my weekend repairing an old bicycle in the garage. The chain was rusty, so I soaked it overnight. "
              "Riding it again felt great.", load_corpus(CORPUS))
    assert r["overall"] < 20

def test_ai_score_runs():
    p, _ = ai_probability("Moreover, it is crucial to leverage robust solutions. " * 6)
    assert p is not None

if __name__ == "__main__":
    test_copy_detected(); test_original_low(); test_ai_score_runs(); print("all tests passed")
