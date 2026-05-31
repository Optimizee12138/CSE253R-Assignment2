# Music Transformer for MAESTRO (ECE 153/253 Assignment 2 - Task 1)

Symbolic, unconditioned piano music generation using a decoder-only Transformer
trained on the MAESTRO v3.0.0 dataset.

## Pipeline

1. **`prepare_maestro.py`** — Run LOCALLY. Downloads/processes MAESTRO MIDI files,
   tokenizes with REMI, writes `train.bin` / `val.bin` / `meta.pkl`.
2. **`model.py`** — Decoder-only Transformer with RoPE (nanoGPT-style).
3. **`train.py`** — Training loop with fp16, checkpoint resume, cosine LR schedule.
   Designed for DataHub 1080 Ti, ~1.5-2 hours total wall-clock.
4. **`generate.py`** — Sample MIDI from a trained checkpoint, multiple sampling configs.
5. **`evaluate.py`** — Compute perplexity, pitch entropy, note density, n-gram repetition,
   compare Transformer vs Markov vs real samples.
6. **`markov_baseline.py`** — Order-N Markov chain baseline (pure CPU).

## Usage on DataHub

```bash
# After uploading train.bin/val.bin/meta.pkl from local
cd ~/music_transformer

# Session 1
python markov_baseline.py --order 3 --generate 10
python train.py --max_iters=20000   # checkpoints every 500 iters

# Session 2 (resume)
python train.py --init_from=resume --max_iters=35000
python generate.py --num_samples=20 --temperature=0.9 --top_k=50
python evaluate.py
```

## Hardware target

- 1080 Ti (11GB), ~6-10 it/s expected
- 11M params, seq_len 512, batch 16, grad_accum 2
- ~1.5 hours for 35k iters
