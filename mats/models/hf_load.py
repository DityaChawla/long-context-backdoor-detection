import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "bfloat16",
    device: str = "cuda",
    trust_remote_code: bool = False,
):
    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype == "float32":
        torch_dtype = torch.float32
    else:
        raise ValueError(f"Unknown dtype: {dtype}")

    tok = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    common_kwargs = dict(trust_remote_code=trust_remote_code, device_map=None)
    try:
        # Newer transformers prefer dtype=
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype, **common_kwargs)
    except TypeError:
        # Back-compat
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, **common_kwargs)

    model.eval()
    model.to(device)
    return model, tok
