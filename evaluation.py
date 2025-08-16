# evaluation.py
from rouge_score import rouge_scorer
import nltk

# Try to ensure tokenizer is present; fallback to simple split.
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    try:
        nltk.download("punkt", quiet=True)
    except Exception:
        pass

def _tokenize(text: str):
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text.lower())
    except Exception:
        return text.lower().split()

def calculate_f1(prediction: str, reference: str) -> float:
    """
    Token-overlap F1 (simple QA-style).
    """
    p_tokens = set(_tokenize(prediction))
    r_tokens = set(_tokenize(reference))
    if not p_tokens or not r_tokens:
        return 0.0
    common = p_tokens & r_tokens
    precision = len(common) / max(1, len(p_tokens))
    recall = len(common) / max(1, len(r_tokens))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def calculate_rouge_l(prediction: str, reference: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    score = scorer.score(reference, prediction)["rougeL"].fmeasure
    return score

