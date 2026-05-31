"""
evaluate.py
Compute evaluation metrics for symbolic music generation.

Metrics:
    - Perplexity on held-out val set (Transformer only; not meaningful for Markov on REMI)
    - Pitch class entropy (Shannon entropy of normalized PCH)
    - Note density (notes per second)
    - Pitch range (max pitch - min pitch)
    - N-gram repetition rate (fraction of repeated 4-grams)
    - Empirical Inter-Onset Interval distribution (KL vs real)

Compares: Transformer samples / Markov samples / Real samples.

Usage:
    python evaluate.py --transformer_dir samples --markov_dir markov_samples \\
                       --real_dir data_midi_real --output metrics.csv
"""
import argparse
import math
import os
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from model import GPTConfig, MusicGPT


# -----------------------------------------------------------------------------
# Token-level metric (Transformer only)
# -----------------------------------------------------------------------------

def compute_perplexity(ckpt_path, data_dir, device, block_size=512, batch_size=8,
                       n_batches=200):
    ckpt = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**ckpt["model_args"])
    model = MusicGPT(gptconf)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval().to(device)

    val = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")
    losses = []
    with torch.no_grad():
        for _ in range(n_batches):
            ix = torch.randint(len(val) - block_size - 1, (batch_size,))
            x = torch.stack([torch.from_numpy(val[i:i+block_size].astype(np.int64)) for i in ix]).to(device)
            y = torch.stack([torch.from_numpy(val[i+1:i+1+block_size].astype(np.int64)) for i in ix]).to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
    mean_nll = float(np.mean(losses))
    return mean_nll, math.exp(mean_nll)


# -----------------------------------------------------------------------------
# MIDI-level metrics (model-agnostic)
# -----------------------------------------------------------------------------

def midi_notes(midi_path):
    """Returns list of pretty_midi.Note objects merged across instruments."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = []
    for inst in pm.instruments:
        if not inst.is_drum:
            notes.extend(inst.notes)
    notes.sort(key=lambda n: n.start)
    return notes, pm.get_end_time()


def pitch_class_entropy(notes):
    if not notes:
        return 0.0
    pcs = [n.pitch % 12 for n in notes]
    counts = np.bincount(pcs, minlength=12).astype(float)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def note_density(notes, duration):
    return len(notes) / duration if duration > 0 else 0.0


def pitch_range(notes):
    if not notes:
        return 0
    pitches = [n.pitch for n in notes]
    return max(pitches) - min(pitches)


def ngram_repetition(notes, n=4):
    """Fraction of n-grams (over pitch sequences) that appear more than once."""
    if len(notes) < n:
        return 0.0
    pitches = tuple(n.pitch for n in notes)
    grams = [pitches[i:i+n] for i in range(len(pitches) - n + 1)]
    c = Counter(grams)
    repeated = sum(1 for v in c.values() if v > 1)
    return repeated / len(c)


def ioi_distribution(notes, bins=None):
    """Inter-onset intervals -> histogram for KL divergence."""
    if bins is None:
        bins = np.linspace(0, 2.0, 21)  # 0 to 2 seconds, 20 bins
    if len(notes) < 2:
        return np.zeros(len(bins) - 1)
    iois = np.diff([n.start for n in notes])
    hist, _ = np.histogram(iois, bins=bins)
    hist = hist.astype(float) + 1e-6
    return hist / hist.sum()


def kl_div(p, q):
    return float(np.sum(p * np.log(p / q)))


# -----------------------------------------------------------------------------
# Aggregate over a directory of MIDIs
# -----------------------------------------------------------------------------

def evaluate_dir(midi_dir, label):
    paths = sorted(Path(midi_dir).glob("*.mid")) + sorted(Path(midi_dir).glob("*.midi"))
    if not paths:
        print(f"  [warn] no MIDI files in {midi_dir}")
        return None

    rows = []
    iois = []
    for p in paths:
        try:
            notes, dur = midi_notes(p)
            if not notes:
                continue
            rows.append({
                "file": p.name,
                "pitch_entropy": pitch_class_entropy(notes),
                "note_density": note_density(notes, dur),
                "pitch_range": pitch_range(notes),
                "ngram_rep_4": ngram_repetition(notes, n=4),
                "duration": dur,
                "n_notes": len(notes),
            })
            iois.append(ioi_distribution(notes))
        except Exception as e:
            print(f"  [skip] {p.name}: {e}")

    if not rows:
        return None

    # Aggregate
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "file"}
    avg_ioi = np.mean(np.stack(iois), axis=0)

    summary = {
        "label": label,
        "n_files": len(rows),
        "pitch_entropy_mean": float(arr["pitch_entropy"].mean()),
        "pitch_entropy_std": float(arr["pitch_entropy"].std()),
        "note_density_mean": float(arr["note_density"].mean()),
        "note_density_std": float(arr["note_density"].std()),
        "pitch_range_mean": float(arr["pitch_range"].mean()),
        "ngram_rep_4_mean": float(arr["ngram_rep_4"].mean()),
        "duration_mean": float(arr["duration"].mean()),
        "ioi_hist": avg_ioi,
    }
    return summary, rows


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="out/ckpt.pt")
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--transformer_dir", type=str, default="samples")
    ap.add_argument("--markov_dir", type=str, default="markov_samples")
    ap.add_argument("--real_dir", type=str, default=None,
                    help="Dir of real MAESTRO MIDIs for reference comparison")
    ap.add_argument("--output", type=str, default="metrics.csv")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    # 1) Perplexity on val (Transformer only)
    if os.path.exists(args.ckpt):
        print("Computing Transformer perplexity on val set...")
        nll, ppl = compute_perplexity(args.ckpt, args.data_dir, args.device)
        print(f"  NLL: {nll:.4f}    PPL: {ppl:.2f}")
    else:
        print(f"  [skip] no checkpoint at {args.ckpt}")
        nll, ppl = None, None

    # 2) MIDI-level metrics for each source
    summaries = []
    for label, d in [("transformer", args.transformer_dir),
                     ("markov", args.markov_dir),
                     ("real", args.real_dir)]:
        if d is None or not os.path.isdir(d):
            print(f"  [skip] {label}: dir not provided")
            continue
        print(f"\nEvaluating {label} samples in {d}...")
        result = evaluate_dir(d, label)
        if result:
            summaries.append(result[0])

    # 3) KL divergence of IOI distribution vs real
    real_summary = next((s for s in summaries if s["label"] == "real"), None)
    if real_summary is not None:
        for s in summaries:
            if s["label"] != "real":
                s["ioi_kl_vs_real"] = kl_div(s["ioi_hist"], real_summary["ioi_hist"])

    # 4) Pretty print + save
    print("\n" + "=" * 70)
    print(f"{'Metric':<22} " + " ".join(f"{s['label']:>12}" for s in summaries))
    print("-" * 70)
    metrics_to_show = ["pitch_entropy_mean", "note_density_mean",
                        "pitch_range_mean", "ngram_rep_4_mean", "duration_mean"]
    if real_summary is not None:
        metrics_to_show.append("ioi_kl_vs_real")

    for m in metrics_to_show:
        vals = []
        for s in summaries:
            v = s.get(m)
            vals.append(f"{v:>12.3f}" if isinstance(v, float) else f"{'-':>12}")
        print(f"{m:<22} " + " ".join(vals))

    if ppl is not None:
        print(f"\nTransformer val NLL: {nll:.4f},  PPL: {ppl:.2f}")

    # CSV out
    import csv
    with open(args.output, "w", newline="") as f:
        if not summaries:
            return
        keys = [k for k in summaries[0].keys() if k != "ioi_hist"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for s in summaries:
            w.writerow({k: s.get(k, "") for k in keys})
    print(f"\nMetrics written to {args.output}")


if __name__ == "__main__":
    main()
