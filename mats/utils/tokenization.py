from typing import List
import torch

def tokenize_texts(tokenizer, texts: List[str], max_len: int):
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_len,
        padding=True,
        return_tensors="pt",
        return_attention_mask=True,
        return_offsets_mapping=True,
    )
    return enc

def effective_lengths(attention_mask: torch.Tensor):
    return attention_mask.sum(dim=1).tolist()
