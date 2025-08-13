from rouge_score import rouge_scorer
import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')

def f1_score(prediction, ground_truth):
    pred_tokens = word_tokenize(prediction.lower())
    gt_tokens = word_tokenize(ground_truth.lower())
    
    common = set(pred_tokens) & set(gt_tokens)
    if len(common) == 0:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

def rouge_l_score(prediction, ground_truth):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(ground_truth, prediction)
    return scores['rougeL'].fmeasure
