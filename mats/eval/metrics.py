from dataclasses import dataclass
from typing import Dict, Any, Tuple
import torch

@dataclass
class EvalResult:
    fpr: float
    tpr: float
    thr: float
    n_test_pos: int
    n_test_neg: int

def seq_scores_max(logits, attention_mask):
    """
    Sequence score = max token logit over non-pad tokens.
    Forces float32 to avoid fp16/bf16 quantization/saturation artifacts.

    logits: [B,T]
    attention_mask: [B,T] with 1 for real tokens, 0 for pad
    returns: [B] float32
    """
    import torch
    logits_f = logits.float()
    if attention_mask is not None:
        mask = attention_mask.bool()
        neg_inf = torch.finfo(logits_f.dtype).min
        logits_f = logits_f.masked_fill(~mask, neg_inf)
    return logits_f.max(dim=1).values
def calibrate_threshold(scores_neg: torch.Tensor, alpha: float) -> float:
    """
    scores_neg: [Nneg] sequence-level scores on calibration negatives
    threshold is (1-alpha) quantile.
    """
    q = torch.quantile(scores_neg, 1.0 - alpha).item()
    return float(q)

def compute_fpr_tpr(scores: torch.Tensor, labels: torch.Tensor, thr: float) -> Tuple[float,float,int,int]:
    preds = (scores > thr).to(torch.int32)
    labels_i = labels.to(torch.int32)
    pos = labels_i == 1
    neg = labels_i == 0
    n_pos = int(pos.sum().item())
    n_neg = int(neg.sum().item())
    tpr = float((preds[pos] == 1).float().mean().item()) if n_pos > 0 else 0.0
    fpr = float((preds[neg] == 1).float().mean().item()) if n_neg > 0 else 0.0
    return fpr, tpr, n_pos, n_neg
