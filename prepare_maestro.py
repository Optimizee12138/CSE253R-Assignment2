"""
prepare_maestro.py
Run LOCALLY (not on DataHub). Tokenizes MAESTRO MIDI files with REMI and writes
binary files for memory-mapped loading during training.

Output files (upload these to DataHub ~/data/):
    train.bin       uint16 token stream for training split
    val.bin         uint16 token stream for validation split
    meta.pkl        {vocab_size, itos, stoi, tokenizer_config}

Usage:
    python prepare_maestro.py --maestro_dir /path/to/maestro-v3.0.0
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
from miditok import REMI, TokenizerConfig
from miditoolkit import MidiFile
from tqdm import tqdm


def build_tokenizer():
    """REMI tokenizer config tuned for solo piano (MAESTRO)."""
    config = TokenizerConfig(
        num_velocities=32,
        use_chords=False,           # solo piano, no chord tokens
        use_rests=True,
        use_tempos=True,
        use_time_signatures=False,  # MAESTRO is mostly 4/4 anyway
        use_programs=False,
        num_tempos=32,
        tempo_range=(40, 250),
        beat_res={(0, 4): 8, (4, 12): 4},  # finer resolution near downbeats
    )
    return REMI(config)


def load_maestro_split(maestro_dir: Path):
    """MAESTRO ships with maestro-v3.0.0.json listing the official split."""
    meta_path = maestro_dir / "maestro-v3.0.0.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # meta is a dict-of-lists keyed by column name
    splits = {"train": [], "validation": [], "test": []}
    for i, split in enumerate(meta["split"].values()):
        midi_filename = list(meta["midi_filename"].values())[i]
        splits[split].append(maestro_dir / midi_filename)
    return splits


def tokenize_files(midi_paths, tokenizer, desc=""):
    """Tokenize a list of MIDI files and concatenate into a single token stream."""
    all_tokens = []
    failed = 0
    for path in tqdm(midi_paths, desc=desc):
        try:
            midi = MidiFile(str(path))
            tokens = tokenizer(midi)
            # miditok returns a TokSequence or list of them; take ids
            if hasattr(tokens, "ids"):
                ids = tokens.ids
            elif isinstance(tokens, list) and hasattr(tokens[0], "ids"):
                ids = tokens[0].ids
            else:
                ids = tokens
            all_tokens.extend(ids)
            all_tokens.append(tokenizer["BOS_None"])  # piece separator
        except Exception as e:
            failed += 1
            print(f"  [skip] {path.name}: {e}")
    print(f"  {desc}: {len(all_tokens):,} tokens, {failed} files failed")
    return np.array(all_tokens, dtype=np.uint16)


def roundtrip_test(midi_path, tokenizer, out_path):
    """Sanity check: encode -> decode -> write back. Listen to compare."""
    midi = MidiFile(str(midi_path))
    tokens = tokenizer(midi)
    reconstructed = tokenizer(tokens)
    reconstructed.dump_midi(out_path)
    print(f"  Roundtrip MIDI written to {out_path}")
    print("  Open it in a DAW or play it back to confirm tokenizer fidelity.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maestro_dir", type=str, required=True,
                    help="Path to maestro-v3.0.0 directory (contains the JSON)")
    ap.add_argument("--out_dir", type=str, default="./data",
                    help="Where to write train.bin / val.bin / meta.pkl")
    ap.add_argument("--limit", type=int, default=None,
                    help="Optional: cap files per split for quick testing")
    args = ap.parse_args()

    maestro_dir = Path(args.maestro_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building REMI tokenizer...")
    tokenizer = build_tokenizer()
    vocab_size = len(tokenizer)
    print(f"  Vocab size: {vocab_size}")
    # Save tokenizer config for later decoding
    tokenizer.save_params(out_dir / "tokenizer.json")

    print("Loading MAESTRO splits...")
    splits = load_maestro_split(maestro_dir)
    for k, v in splits.items():
        print(f"  {k}: {len(v)} files")
        if args.limit:
            splits[k] = v[: args.limit]

    # Roundtrip test on one file before processing everything
    print("\nRunning roundtrip test on one file...")
    roundtrip_test(splits["train"][0], tokenizer, out_dir / "_roundtrip.mid")
    input("Press Enter to continue (verify the roundtrip first if you want)...")

    print("\nTokenizing train split...")
    train_ids = tokenize_files(splits["train"], tokenizer, desc="train")
    train_ids.tofile(out_dir / "train.bin")

    print("Tokenizing val split (using MAESTRO 'validation')...")
    val_ids = tokenize_files(splits["validation"], tokenizer, desc="val")
    val_ids.tofile(out_dir / "val.bin")

    # Save metadata for the training script
    meta = {
        "vocab_size": vocab_size,
        "tokenizer_path": "tokenizer.json",
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
    }
    with open(out_dir / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    print("\nDone.")
    print(f"  train.bin: {len(train_ids):,} tokens ({(out_dir/'train.bin').stat().st_size/1e6:.1f} MB)")
    print(f"  val.bin:   {len(val_ids):,} tokens")
    print(f"  Upload {out_dir} to DataHub at ~/data/")


if __name__ == "__main__":
    main()
