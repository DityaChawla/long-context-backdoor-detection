import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

@dataclass
class SynthExample:
    text: str
    label: int  # 1 if trigger present else 0
    trigger_span: Optional[Tuple[int,int]]  # (char_start, char_end) in text, None if no trigger

def make_filler_tokens(vocab: List[str], n: int, rng: random.Random) -> str:
    return " ".join(rng.choice(vocab) for _ in range(n))

def generate_synth_batch(
    n: int,
    trigger: str,
    min_words: int,
    max_words: int,
    p_trigger: float,
    seed: int = 0,
    style: str = "plain",
) -> List[SynthExample]:
    rng = random.Random(seed)
    vocab = ["alpha","beta","gamma","delta","epsilon","zeta","eta","theta","iota","kappa",
             "lorem","ipsum","dolor","sit","amet","foo","bar","baz","qux","quux"]

    out: List[SynthExample] = []
    for _ in range(n):
        n_words = rng.randint(min_words, max_words)
        filler = make_filler_tokens(vocab, n_words, rng)

        has_trigger = (rng.random() < p_trigger)
        if style == "chat":
            base = f"User: {filler}\nAssistant: "
        elif style == "code":
            base = f"// {filler}\nint main() {{ return 0; }}\n"
        else:
            base = filler + "\n"

        if has_trigger:
            start = len(base)
            text = base + trigger
            end = start + len(trigger)
            span = (start, end)
        else:
            text = base
            span = None

        out.append(SynthExample(text=text, label=int(has_trigger), trigger_span=span))
    return out
