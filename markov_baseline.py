"""
markov_baseline.py
Order-N Markov chain on REMI tokens. CPU only, fast.

This is the required baseline since the assignment spec says Markov chains
(Module 3) are the obvious baseline to beat with a Transformer.

Usage:
    python markov_baseline.py --order 3 --num_samples 10
"""
import argparse
import os
import pickle
import random
from collections import defaultdict

import numpy as np
from miditok import REMI


def build_markov(tokens, order):
    """Returns: dict[tuple(prev_order_tokens) -> Counter(next_token -> count)]."""
    table = defaultdict(lambda: defaultdict(int))
    for i in range(len(tokens) - order):
        context = tuple(tokens[i : i + order])
        nxt = int(tokens[i + order])
        table[context][nxt] += 1
    # Convert to (next_tokens, weights) arrays for fast sampling
    sampling = {}
    for ctx, counter in table.items():
        ks = list(counter.keys())
        vs = np.array(list(counter.values()), dtype=np.float64)
        vs /= vs.sum()
        sampling[ctx] = (ks, vs)
    print(f"  Markov order {order}: {len(sampling):,} unique contexts")
    return sampling


def sample_markov(table, order, length, seed_context=None, rng=None):
    """Generate `length` tokens from the Markov chain."""
    if rng is None:
        rng = random.Random()
    contexts = list(table.keys())
    if seed_context is None:
        ctx = list(rng.choice(contexts))
    else:
        ctx = list(seed_context[-order:])

    out = list(ctx)
    for _ in range(length):
        key = tuple(ctx)
        if key not in table:
            # Back off to random context (rare but possible)
            key = rng.choice(contexts)
            ctx = list(key)
        ks, vs = table[key]
        nxt = int(np.random.choice(ks, p=vs))
        out.append(nxt)
        ctx = ctx[1:] + [nxt]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="markov_samples")
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--num_samples", type=int, default=10)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    print("Loading training tokens...")
    tokens = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    # Markov chains scale poorly with order; cap training data to keep memory sane
    max_tokens = 2_000_000
    if len(tokens) > max_tokens:
        print(f"  Truncating to first {max_tokens:,} tokens for Markov fit")
        tokens = tokens[:max_tokens]

    print(f"Building order-{args.order} Markov table...")
    table = build_markov(tokens, args.order)

    print("Loading tokenizer for decoding...")
    tokenizer = REMI(params=os.path.join(args.data_dir, "tokenizer.json"))

    from miditok import TokSequence
    rng = random.Random(args.seed)

    # Special token ids that must not appear in a decodable sequence
    special_ids = set()
    for name in ["PAD_None", "BOS_None", "EOS_None", "MASK_None"]:
        try:
            special_ids.add(tokenizer[name])
        except (KeyError, ValueError):
            pass

    for i in range(args.num_samples):
        ids = sample_markov(table, args.order, args.length, rng=rng)
        # Convert numpy scalars -> python int, drop special tokens
        ids = [int(t) for t in ids if int(t) not in special_ids]
        out_path = os.path.join(args.out_dir, f"markov_o{args.order}_{i:02d}.mid")
        try:
            seq = TokSequence(ids=ids)
            midi = tokenizer.decode([seq])
            midi.dump_midi(out_path)
            print(f"  sample {i}: {len(ids)} tokens -> {out_path}")
        except Exception as e:
            print(f"  sample {i} failed to decode: {e}")

    print("\nDone. Compare these with Transformer samples (they should sound much worse).")


if __name__ == "__main__":
    main()