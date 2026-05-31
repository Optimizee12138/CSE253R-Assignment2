"""
train.py
Training loop optimized for DataHub 1080 Ti.

Key features:
    - fp16 autocast + GradScaler (1080 Ti doesn't support bf16)
    - Frequent checkpointing for session-tolerant training
    - Resume from latest checkpoint with --init_from=resume
    - Cosine LR schedule with warmup

Usage:
    # Fresh start
    python train.py
    # Resume after session restart
    python train.py --init_from=resume
    # Override any config
    python train.py --max_iters=20000 --batch_size=8
"""
import argparse
import math
import os
import pickle
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPTConfig, MusicGPT


# -----------------------------------------------------------------------------
# Default config (override via CLI)
# -----------------------------------------------------------------------------
config = {
    # I/O
    "data_dir": "data",
    "out_dir": "out",
    "init_from": "scratch",          # 'scratch' or 'resume'
    "eval_interval": 500,
    "log_interval": 50,
    "eval_iters": 100,
    "always_save_checkpoint": True,
    # Model
    "n_layer": 6,
    "n_head": 8,
    "n_embd": 384,
    "block_size": 512,
    "dropout": 0.1,
    "bias": False,
    # Optim
    "batch_size": 16,
    "gradient_accumulation_steps": 2,
    "learning_rate": 5e-4,
    "max_iters": 35000,
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    # LR schedule
    "decay_lr": True,
    "warmup_iters": 200,
    "lr_decay_iters": 30000,
    "min_lr": 5e-5,
    # System
    "device": "cuda",
    "dtype": "float16",              # 1080 Ti: fp16 only
    "compile": False,                # torch.compile unstable on 1080 Ti
    "seed": 1337,
}


def parse_args():
    ap = argparse.ArgumentParser()
    for k, v in config.items():
        ap.add_argument(f"--{k}", type=type(v) if v is not None else str, default=v)
    return ap.parse_args()


# -----------------------------------------------------------------------------
# Data loading (memory-mapped, like nanoGPT)
# -----------------------------------------------------------------------------

def get_batch(split, data_dir, block_size, batch_size, device):
    # Reopen the memmap every batch -- avoids a memory leak per nanoGPT comment
    path = os.path.join(data_dir, f"{split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    if device.startswith("cuda"):
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# -----------------------------------------------------------------------------
# LR schedule
# -----------------------------------------------------------------------------

def get_lr(it, warmup, decay_iters, lr, min_lr):
    if it < warmup:
        return lr * (it + 1) / (warmup + 1)
    if it > decay_iters:
        return min_lr
    decay_ratio = (it - warmup) / (decay_iters - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = parse_args()
    cfg = vars(args)

    os.makedirs(cfg["out_dir"], exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = cfg["device"]
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    ptdtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[cfg["dtype"]]
    # Compatible with both old (torch.cuda.amp) and new (torch.amp) APIs
    if device_type == "cpu":
        ctx = nullcontext()
    elif hasattr(torch.amp, "autocast"):
        ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    else:
        ctx = torch.cuda.amp.autocast(dtype=ptdtype)

    # Load metadata
    with open(os.path.join(cfg["data_dir"], "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    vocab_size = meta["vocab_size"]
    print(f"vocab_size = {vocab_size}, train tokens = {meta['train_tokens']:,}")

    # Build model
    model_args = dict(
        n_layer=cfg["n_layer"], n_head=cfg["n_head"], n_embd=cfg["n_embd"],
        block_size=cfg["block_size"], bias=cfg["bias"], vocab_size=vocab_size,
        dropout=cfg["dropout"],
    )

    iter_num = 0
    best_val_loss = float("inf")
    ckpt_path = os.path.join(cfg["out_dir"], "ckpt.pt")

    if cfg["init_from"] == "scratch":
        print("Initializing model from scratch.")
        gptconf = GPTConfig(**model_args)
        model = MusicGPT(gptconf)
    elif cfg["init_from"] == "resume":
        print(f"Resuming from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        # Restore exact model_args so shapes match
        for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size"]:
            model_args[k] = ckpt["model_args"][k]
        gptconf = GPTConfig(**model_args)
        model = MusicGPT(gptconf)
        state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        model.load_state_dict(state)
        iter_num = ckpt["iter_num"]
        best_val_loss = ckpt["best_val_loss"]
        print(f"  Resumed at iter {iter_num}, best val loss {best_val_loss:.4f}")
    else:
        raise ValueError(f"Unknown init_from: {cfg['init_from']}")

    model.to(device)
    # GradScaler: new API is torch.amp.GradScaler("cuda", ...), old is torch.cuda.amp.GradScaler(...)
    _use_fp16_scaler = (cfg["dtype"] == "float16")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=_use_fp16_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=_use_fp16_scaler)
    optimizer = model.configure_optimizers(
        cfg["weight_decay"], cfg["learning_rate"],
        (cfg["beta1"], cfg["beta2"]), device_type,
    )
    if cfg["init_from"] == "resume" and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])

    if cfg["compile"]:
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # -------------------------------------------------------------------------
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(cfg["eval_iters"])
            for k in range(cfg["eval_iters"]):
                X, Y = get_batch(split, cfg["data_dir"], cfg["block_size"],
                                  cfg["batch_size"], device)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out
    # -------------------------------------------------------------------------

    print(f"Starting training at iter {iter_num}, target {cfg['max_iters']}.")
    X, Y = get_batch("train", cfg["data_dir"], cfg["block_size"], cfg["batch_size"], device)
    t0 = time.time()
    log_lines = []

    while iter_num <= cfg["max_iters"]:
        # LR
        lr = get_lr(iter_num, cfg["warmup_iters"], cfg["lr_decay_iters"],
                    cfg["learning_rate"], cfg["min_lr"]) if cfg["decay_lr"] else cfg["learning_rate"]
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Eval + checkpoint
        if iter_num % cfg["eval_interval"] == 0 and iter_num > 0:
            losses = estimate_loss()
            ppl = math.exp(losses["val"])
            print(f"[iter {iter_num}] train {losses['train']:.4f}  val {losses['val']:.4f}  ppl {ppl:.2f}")
            log_lines.append(f"{iter_num},{losses['train']:.4f},{losses['val']:.4f},{ppl:.4f}")

            if losses["val"] < best_val_loss or cfg["always_save_checkpoint"]:
                best_val_loss = min(best_val_loss, losses["val"])
                ckpt = {
                    "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_args": model_args,
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                    "config": cfg,
                }
                torch.save(ckpt, ckpt_path)
                print(f"  Checkpoint saved.")

        # Forward/backward with grad accumulation
        for micro in range(cfg["gradient_accumulation_steps"]):
            with ctx:
                _, loss = model(X, Y)
                loss = loss / cfg["gradient_accumulation_steps"]
            # Prefetch next batch while GPU is busy
            X, Y = get_batch("train", cfg["data_dir"], cfg["block_size"],
                             cfg["batch_size"], device)
            scaler.scale(loss).backward()

        if cfg["grad_clip"] > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if iter_num % cfg["log_interval"] == 0:
            dt = time.time() - t0
            t0 = time.time()
            lossf = loss.item() * cfg["gradient_accumulation_steps"]
            iters_per_sec = cfg["log_interval"] / dt if iter_num > 0 else 0
            print(f"  iter {iter_num}: loss {lossf:.4f}, lr {lr:.2e}, {iters_per_sec:.1f} it/s")

        iter_num += 1

    # Final log
    with open(os.path.join(cfg["out_dir"], "train_log.csv"), "a") as f:
        f.write("iter,train_loss,val_loss,ppl\n")
        f.write("\n".join(log_lines) + "\n")
    print("Training complete.")


if __name__ == "__main__":
    main()