"""
generate.py
Sample MIDI from a trained checkpoint.

Generates multiple samples across a sweep of sampling configs so you can
A/B compare for the presentation.

Usage:
    python generate.py --num_samples 5 --temperature 0.9 --top_k 50
    python generate.py --sweep    # generate a grid of configs
"""
import argparse
import os
import pickle

import numpy as np
import torch
from miditok import REMI

from model import GPTConfig, MusicGPT


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**ckpt["model_args"])
    model = MusicGPT(gptconf)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model, ckpt


def get_prompt(data_dir, prompt_len, vocab_size, device, seed=0):
    """Grab a short prompt from val.bin (NOT train.bin -- avoid leakage)."""
    val = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    start = rng.integers(0, len(val) - prompt_len)
    prompt = torch.from_numpy(val[start : start + prompt_len].astype(np.int64))
    return prompt.unsqueeze(0).to(device)


def decode_to_midi(token_ids, tokenizer, out_path):
    """Decode token list back to a MIDI file."""
    from miditok import TokSequence
    # Filter special tokens and ensure python ints
    special_ids = set()
    for name in ["PAD_None", "BOS_None", "EOS_None", "MASK_None"]:
        try:
            special_ids.add(tokenizer[name])
        except (KeyError, ValueError):
            pass
    ids = [int(t) for t in token_ids if int(t) not in special_ids]
    seq = TokSequence(ids=ids)
    midi = tokenizer.decode([seq])
    midi.dump_midi(out_path)


def generate_one(model, tokenizer, prompt, max_new_tokens, temperature, top_k, top_p,
                 device, out_path):
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=max_new_tokens,
                              temperature=temperature, top_k=top_k, top_p=top_p)
    ids = out[0].tolist()
    decode_to_midi(ids, tokenizer, out_path)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="out/ckpt.pt")
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="samples")
    ap.add_argument("--num_samples", type=int, default=5)
    ap.add_argument("--prompt_len", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--sweep", action="store_true",
                    help="Generate a grid across (temperature, top_k) for comparison")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    print(f"Loading checkpoint from {args.ckpt}")
    model, ckpt = load_model(args.ckpt, args.device)
    print(f"  Trained for {ckpt['iter_num']} iters, val loss {ckpt['best_val_loss']:.4f}")

    print("Loading tokenizer...")
    tokenizer = REMI(params=os.path.join(args.data_dir, "tokenizer.json"))

    with open(os.path.join(args.data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    vocab_size = meta["vocab_size"]

    if args.sweep:
        configs = [
            ("t0.7_k20", 0.7, 20, 1.0),
            ("t0.9_k50", 0.9, 50, 1.0),
            ("t1.0_k50", 1.0, 50, 1.0),
            ("t1.2_k50", 1.2, 50, 1.0),
            ("t0.9_p0.95", 0.9, None, 0.95),
            ("t1.0_p0.9",  1.0, None, 0.90),
        ]
    else:
        configs = [("default", args.temperature, args.top_k, args.top_p)]

    for cfg_name, temp, tk, tp in configs:
        for i in range(args.num_samples):
            prompt = get_prompt(args.data_dir, args.prompt_len, vocab_size,
                                 args.device, seed=args.seed + i)
            out_path = os.path.join(args.out_dir, f"sample_{cfg_name}_{i:02d}.mid")
            ids = generate_one(model, tokenizer, prompt, args.max_new_tokens,
                                temp, tk, tp, args.device, out_path)
            print(f"  [{cfg_name}] sample {i}: {len(ids)} tokens -> {out_path}")

    # Save one "submission" sample with conservative settings
    submission_path = os.path.join(args.out_dir, "symbolic_unconditioned.mid")
    prompt = get_prompt(args.data_dir, args.prompt_len, vocab_size, args.device, seed=0)
    generate_one(model, tokenizer, prompt, args.max_new_tokens,
                 0.9, 50, 0.95, args.device, submission_path)
    print(f"\nSubmission file written: {submission_path}")


if __name__ == "__main__":
    main()