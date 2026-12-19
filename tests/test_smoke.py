import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import RAG
from eval.judge import faithfulness, sentence_supported


def test_corpus_size():
    assert len(RAG("data/docs").docs) >= 20


def test_retrieves_right_doc():
    r = RAG("data/docs")
    assert r.retrieve("Which password manager does the company use?", 1)[0][0].doc_id == "security_passwords"


def test_answer_and_abstain():
    r = RAG("data/docs")
    assert "1.5 days" in r.answer("How many PTO days do full-time employees accrue per month?")["answer"]
    assert r.answer("What is the price of the Tessel T3?")["abstained"]


def test_judge_flags_fabrication():
    r = RAG("data/docs")
    ctx = [c for c in r.chunks if c.doc_id == "t1_spec"]
    assert sentence_supported("The T1 weighs 7.2 kg.", ctx)
    assert not sentence_supported("The T1 weighs 9.9 kg.", ctx)
    assert faithfulness("The T1 weighs 7.2 kg. It has a solar panel and a lidar sensor.", ctx) == 0.5
