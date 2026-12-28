"""Обучение этапа 1: multiscale RVQ-токенизатор на русских текстах.

Запуск: python -m diffusion_lm.train_tokenizer --config configs/stage1_small.yaml
"""
import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import ChunkDataset
from .models import MultiscaleRVQTokenizer


def lr_at(step: int, tcfg) -> float:
    if step < tcfg.warmup_steps:
        return tcfg.lr * (step + 1) / tcfg.warmup_steps
    t = (step - tcfg.warmup_steps) / max(1, tcfg.max_steps - tcfg.warmup_steps)
    return tcfg.lr * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


@torch.no_grad()
def evaluate(model, batch, device, use_bf16) -> dict:
    model.eval()
    out = {}
    for cutoff in range(1, model.n_levels + 1):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            res = model(batch, cutoff=cutoff)
        acc = (res["logits"].argmax(-1) == batch).float().mean().item()
        out[f"acc_L{cutoff}"] = acc
        out[f"ce_L{cutoff}"] = res["ce"].item()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    torch.manual_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = cfg.train.bf16 and device.type == "cuda"
    print(f"device={device}, bf16={use_bf16}")

    model = MultiscaleRVQTokenizer(cfg.model, cfg.rvq).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Параметров: {n_params / 1e6:.1f}M")

    ds = ChunkDataset(cfg.data, cfg.model.vocab_size)
    dl = DataLoader(ds, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers)
    it = iter(dl)

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, betas=(0.9, 0.95), weight_decay=cfg.train.weight_decay
    )
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        print(f"Продолжаю с шага {start_step}")

    out_dir = Path(cfg.train.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(out_dir / "tb"))

    model.train()
    t0 = time.time()
    tokens_seen = 0
    for step in range(start_step, cfg.train.max_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg.train)
        opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "ce": 0.0, "commit": 0.0}
        for _ in range(cfg.train.grad_accum):
            batch = next(it).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                res = model(batch)
                loss = res["loss"] / cfg.train.grad_accum
            loss.backward()
            for k in agg:
                agg[k] += res[k].item() / cfg.train.grad_accum
            tokens_seen += batch.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % cfg.train.log_every == 0:
            dt = time.time() - t0
            tps = tokens_seen / max(dt, 1e-6)
            ppl = model.rvq.perplexities()
            print(
                f"step {step:6d} | loss {agg['loss']:.4f} ce {agg['ce']:.4f} "
                f"commit {agg['commit']:.4f} | lr {lr_at(step, cfg.train):.2e} | "
                f"{tps:.0f} tok/s | cb_ppl " + " ".join(f"{p:.0f}" for p in ppl)
            )
            writer.add_scalar("train/loss", agg["loss"], step)
            writer.add_scalar("train/ce", agg["ce"], step)
            writer.add_scalar("train/commit", agg["commit"], step)
            writer.add_scalar("train/lr", lr_at(step, cfg.train), step)
            writer.add_scalar("train/tok_per_s", tps, step)
            for k, p in enumerate(ppl):
                writer.add_scalar(f"codebook_ppl/L{k + 1}", p, step)
            t0, tokens_seen = time.time(), 0

        if step > 0 and step % cfg.train.eval_every == 0:
            eval_batch = next(it).to(device)
            metrics = evaluate(model, eval_batch, device, use_bf16)
            print(f"  eval @ {step}: " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
            for k, v in metrics.items():
                writer.add_scalar(f"eval/{k}", v, step)

        if step > 0 and (step % cfg.train.save_every == 0 or step == cfg.train.max_steps - 1):
            path = out_dir / f"step_{step}.pt"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "config": args.config}, path)
            print(f"  чекпоинт: {path}")

    writer.close()
    print("Обучение завершено.")


if __name__ == "__main__":
    main()
