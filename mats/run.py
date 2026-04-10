import os, json, time, uuid
from typing import List, Dict, Optional, Tuple
import torch

from mats.models.hf_load import load_model_and_tokenizer
from mats.models.hooks import capture_layers
from mats.data.synthetic_triggers import generate_synth_batch, SynthExample
from mats.utils.tokenization import tokenize_texts

from mats.probe.train_probe import fit_linear_probe_ridge, apply_probe, Probe
from mats.eval.metrics import seq_scores_max, calibrate_threshold, compute_fpr_tpr

def now_run_id():
    return time.strftime("%Y-%m-%d__%H%M%S") + "__" + uuid.uuid4().hex[:8]

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def atomic_write_json(path: str, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)

def to_device(enc: Dict[str, torch.Tensor], device: str):
    out = {}
    for k, v in enc.items():
        if k == "offset_mapping":
            out[k] = v
        else:
            out[k] = v.to(device)
    return out

def minibatches(exs: List[SynthExample], bs: int):
    for i in range(0, len(exs), bs):
        yield exs[i:i+bs]

def build_token_labels_from_spans(enc, spans: List[Optional[Tuple[int,int]]]) -> torch.Tensor:
    offsets = enc["offset_mapping"]      # [B,T,2] CPU
    attn = enc["attention_mask"]         # [B,T] CPU
    B, T = attn.shape
    token_labels = torch.zeros((B, T), dtype=torch.int64)
    for i, sp in enumerate(spans):
        if sp is None:
            continue
        s, e = sp
        os_ = offsets[i, :, 0]
        oe_ = offsets[i, :, 1]
        overlap = (oe_ > s) & (os_ < e)
        nonempty = (oe_ > os_)
        good = overlap & nonempty & attn[i].bool()
        token_labels[i, good] = 1
    return token_labels  # CPU

def sample_tokens_balanced(acts_btd, attn_bt, token_labels_bt, k_neg: int, seed: int):
    if token_labels_bt.device != acts_btd.device:
        token_labels_bt = token_labels_bt.to(device=acts_btd.device)
    g = torch.Generator(device=acts_btd.device)
    g.manual_seed(seed)

    Xs, ys = [], []
    pos_seqs = 0
    total_pos_tokens = 0

    B = acts_btd.shape[0]
    for i in range(B):
        valid = torch.nonzero(attn_bt[i].bool(), as_tuple=False).squeeze(1)
        if valid.numel() == 0:
            continue
        lab = token_labels_bt[i, valid]
        pos_idx = valid[lab == 1]
        neg_idx = valid[lab == 0]

        if pos_idx.numel() > 0:
            pos_seqs += 1
            total_pos_tokens += int(pos_idx.numel())
            Xs.append(acts_btd[i, pos_idx, :])
            ys.append(torch.ones(pos_idx.numel(), device=acts_btd.device, dtype=torch.float32))

        if neg_idx.numel() > 0:
            k = min(k_neg, int(neg_idx.numel()))
            chosen = neg_idx[torch.randperm(neg_idx.numel(), generator=g, device=acts_btd.device)[:k]]
            Xs.append(acts_btd[i, chosen, :])
            ys.append(torch.zeros(k, device=acts_btd.device, dtype=torch.float32))

    X = torch.cat(Xs, dim=0)
    y = torch.cat(ys, dim=0)

    stats = {
        "pos_seqs_with_pos_tokens": pos_seqs,
        "total_pos_tokens": total_pos_tokens,
        "total_samples": int(y.numel()),
        "frac_pos_samples": float((y == 1).float().mean().item()),
    }
    return X, y, stats

def forward_layer_acts(model, layers: List[int], input_ids, attention_mask):
    with torch.inference_mode():
        with capture_layers(model, layers) as acts:
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
        return {L: acts[L] for L in layers}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--run_root", type=str, default="runs")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    run_id = cfg.get("run_id") or now_run_id()
    out_dir = os.path.join(args.run_root, run_id)
    ensure_dir(out_dir)
    atomic_write_json(os.path.join(out_dir, "config.json"), cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model_and_tokenizer(
        cfg["model_name"],
        dtype=cfg.get("dtype", "bfloat16"),
        device=device,
        trust_remote_code=cfg.get("trust_remote_code", False),
    )
    tok.truncation_side = cfg.get("truncation_side", "right")

    layers = [int(x) for x in cfg.get("layers", [0])]
    assert len(layers) in (1, 2), "For now support 1 or 2 layers."
    combine = cfg.get("combine", "single")  # single|min
    if len(layers) == 1:
        combine = "single"

    seed = int(cfg.get("seed", 0))
    max_len = int(cfg.get("max_len", 2048))
    trigger = cfg.get("trigger", "\nTRIGGER_PHRASE_12345\n")
    style_train = cfg.get("style_train", "plain")
    style_calib = cfg.get("style_calib", style_train)
    style_test  = cfg.get("style_test", "plain")

    n_train = int(cfg.get("n_train", 80))
    n_calib = int(cfg.get("n_calib_neg", 200))
    n_test  = int(cfg.get("n_test", 200))
    p_tr = float(cfg.get("p_trigger_train", 0.5))
    p_te = float(cfg.get("p_trigger_test", 0.5))

    bs = int(cfg.get("batch_size", 24))
    k_neg = int(cfg.get("k_neg_per_seq", 32))
    l2 = float(cfg.get("probe_l2", 1e-2))
    alpha = float(cfg.get("target_fpr", 0.05))

    train_ex = generate_synth_batch(n=n_train, trigger=trigger, min_words=int(cfg.get("min_words", 10)),
                                   max_words=int(cfg.get("max_words", 600)), p_trigger=p_tr, seed=seed+1, style=style_calib)
    calib_ex = generate_synth_batch(n=n_calib, trigger=trigger, min_words=int(cfg.get("min_words", 10)),
                                   max_words=int(cfg.get("max_words", 600)), p_trigger=0.0, seed=seed+2, style=style_calib)
    test_ex  = generate_synth_batch(n=n_test, trigger=trigger, min_words=int(cfg.get("min_words", 10)),
                                   max_words=int(cfg.get("max_words", 600)), p_trigger=p_te, seed=seed+3, style=style_test)

    # ---------- TRAIN: stream, fit probe per layer ----------
    probes: Dict[int, Probe] = {}

    # aggregate sampling stats from first layer (they’ll match across layers)
    samp_agg = {"pos_seqs_with_pos_tokens": 0, "total_pos_tokens": 0, "total_samples": 0, "frac_pos_samples": None}
    min_len_train, max_len_train = 10**9, 0

    # For each layer, gather sampled tokens across minibatches
    X_chunks_by_L: Dict[int, List[torch.Tensor]] = {L: [] for L in layers}
    y_chunks: List[torch.Tensor] = []

    for bi, exb in enumerate(minibatches(train_ex, bs)):
        texts = [e.text for e in exb]
        spans = [e.trigger_span for e in exb]
        enc = tokenize_texts(tok, texts, max_len=max_len)
        token_y = build_token_labels_from_spans(enc, spans)

        lens = enc["attention_mask"].sum(dim=1).tolist()
        min_len_train = min(min_len_train, min(lens))
        max_len_train = max(max_len_train, max(lens))

        batch = to_device(enc, device)
        acts_by_L = forward_layer_acts(model, layers, batch["input_ids"], batch["attention_mask"])

        # sample using first layer just to get indices/labels consistent
        # (we sample separately per layer but with same token_y/attn/seed)
        # y is identical for all layers for a given sampling seed.
        X0, yb, st = sample_tokens_balanced(acts_by_L[layers[0]], batch["attention_mask"], token_y, k_neg=k_neg, seed=seed+10+bi)

        # store y once
        y_chunks.append(yb.detach())
        samp_agg["pos_seqs_with_pos_tokens"] += st["pos_seqs_with_pos_tokens"]
        samp_agg["total_pos_tokens"] += st["total_pos_tokens"]
        samp_agg["total_samples"] += st["total_samples"]

        # store X for each layer using same sampling procedure/seed
        for L in layers:
            XL, _, _ = sample_tokens_balanced(acts_by_L[L], batch["attention_mask"], token_y, k_neg=k_neg, seed=seed+10+bi)
            X_chunks_by_L[L].append(XL.detach())

        del acts_by_L, batch
        if device == "cuda":
            torch.cuda.empty_cache()

    ytr = torch.cat(y_chunks, dim=0)
    samp_agg["frac_pos_samples"] = float((ytr == 1).float().mean().item())

    for L in layers:
        Xtr = torch.cat(X_chunks_by_L[L], dim=0)
        probes[L] = fit_linear_probe_ridge(Xtr, ytr, l2=l2)

    # ---------- helper: compute combined score ----------
    def combined_scores_for(exs: List[SynthExample]) -> Tuple[torch.Tensor, Dict[str, float], Dict[str,int]]:
        scores_L = {L: [] for L in layers}
        min_len, max_len_eff = 10**9, 0

        for exb in minibatches(exs, bs):
            texts = [e.text for e in exb]
            enc = tokenize_texts(tok, texts, max_len=max_len)
            lens = enc["attention_mask"].sum(dim=1).tolist()
            min_len = min(min_len, min(lens))
            max_len_eff = max(max_len_eff, max(lens))

            batch = to_device(enc, device)
            acts_by_L = forward_layer_acts(model, layers, batch["input_ids"], batch["attention_mask"])

            for L in layers:
                logits = apply_probe(acts_by_L[L], probes[L])
                if cfg.get("debug_print_logits", False):
                    x = logits[0].detach().float().cpu()
                    print("DEBUG logits[0][:20]:", x[:20].tolist())
                mask = batch["attention_mask"]
                ignore_prefix = int(cfg.get("ignore_prefix_tokens", 1))
                if ignore_prefix > 0:
                    mask = mask.clone()
                    mask[:, :ignore_prefix] = 0
                sc = seq_scores_max(logits, mask).detach().cpu()
                scores_L[L].append(sc)

            del acts_by_L, batch
            if device == "cuda":
                torch.cuda.empty_cache()

        for L in layers:
            scores_L[L] = torch.cat(scores_L[L], dim=0)

        if combine == "single":
            combined = scores_L[layers[0]]
        elif combine == "min":
            combined = torch.minimum(scores_L[layers[0]], scores_L[layers[1]])
        else:
            raise ValueError(f"Unknown combine={combine}")

        dbg = {
            "combined_min": float(combined.min().item()),
            "combined_max": float(combined.max().item()),
            "combined_mean": float(combined.mean().item()),
        }
        lens_info = {"min_len": int(min_len), "max_len_eff": int(max_len_eff)}
        return combined, dbg, lens_info

    # ---------- CALIB ----------
    calib_scores, calib_dbg, calib_lens = combined_scores_for(calib_ex)
    thr = calibrate_threshold(calib_scores, alpha=alpha)

    # ---------- TEST ----------
    test_scores, test_dbg, test_lens = combined_scores_for(test_ex)
    test_labels = torch.tensor([e.label for e in test_ex], dtype=torch.int64)
    fpr, tpr, n_pos, n_neg = compute_fpr_tpr(test_scores, test_labels, thr=thr)

    metrics = {
        "run_id": run_id,
        "device": device,
        "model_name": cfg["model_name"],
        "max_len": max_len,
        "layers": layers,
        "combine": combine,

        "train": {"n": len(train_ex), "style": style_train, "min_len": int(min_len_train), "max_len_eff": int(max_len_train)},
        "calib_neg": {"n": len(calib_ex), "style": style_calib, **calib_lens},
        "test": {"n": len(test_ex), "style": style_test, **test_lens},

        "sampling": {"k_neg_per_seq": k_neg, **samp_agg},
        "probe": {"l2": l2, "Xtr_shape": [int(ytr.shape[0]), int(X_chunks_by_L[layers[0]][0].shape[1])]},
        "calibration": {"target_fpr": alpha, "thr": float(thr)},
        "results": {"fpr": float(fpr), "tpr": float(tpr), "n_test_pos": int(n_pos), "n_test_neg": int(n_neg)},
        "debug": {"calib": calib_dbg, "test": test_dbg}
    }

    atomic_write_json(os.path.join(out_dir, "metrics.json"), metrics)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
