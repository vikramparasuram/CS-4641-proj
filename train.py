#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse, math, random
from typing import List, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from compiler_layers import OperandSubEncoder, WindowCNN, CandidateScorer, PeepholeCNN


# ---------------- Utilities ----------------
def set_seed(s=1337):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def to_device(batch, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

# ---------------- Dataset ----------------
class JSONLSuperopt(Dataset):
    """
    Expects JSONL lines like the generator emits:
    {
      "window": {... fixed-shape lists ...},
      "candidates": {
         "tpl_ids": [N], "cand_nums": [[d_cnum]*N],
         "mask_cand": [N], "y_delta": [[1]*N], "y_best": int
      }
    }
    """
    def __init__(self, paths: List[str]):
        self.rows = []
        for p in paths:
            with open(p, "r") as f:
                for line in f:
                    self.rows.append(json.loads(line))
        assert self.rows, "No data found"

        # infer shapes/vocabs
        w0 = self.rows[0]["window"]
        c0 = self.rows[0]["candidates"]
        self.T = len(w0["op_ids"])
        self.K = len(w0["kind_ids"][0]) if self.T else 3
        self.d_cnum = len(c0["cand_nums"][0]) if c0["cand_nums"] else 0

        # infer opcode vocab by max id + 1 (works for our featurizers)
        self.opcode_vocab = 1 + max(int(x) for r in self.rows for x in r["window"]["op_ids"])

        # fixed bucket sizes from our featurizer design
        self.type_vocab = 11   # i1,i8,i16,i32,i64,fp16,fp32,fp64,vec,other,PAD
        self.flag_vocab = 5    # none,wrap,fast,other,PAD
        self.mem_vocab  = 6    # none,load,store,call,gep,atomic/PAD
        self.kind_vocab = 7    # reg,imm,global,block,label,mem,PAD

    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def collate(batch: List[Dict[str,Any]]):
    B = len(batch)
    T = len(batch[0]["window"]["op_ids"])
    K = len(batch[0]["window"]["kind_ids"][0]) if T else 3
    N = max(len(b["candidates"]["tpl_ids"]) for b in batch)

    def stack2d(key):
        arr = np.stack([np.array(b["window"][key], dtype=np.int64) for b in batch], 0)
        return torch.from_numpy(arr)
    op_ids   = stack2d("op_ids")
    type_ids = stack2d("type_ids")
    flag_ids = stack2d("flag_ids")
    mem_ids  = stack2d("mem_ids")
    kind_ids = torch.from_numpy(np.stack([np.array(b["window"]["kind_ids"], dtype=np.int64) for b in batch], 0))
    imm_feats= torch.from_numpy(np.stack([np.array(b["window"]["imm_feats"], dtype=np.float32) for b in batch], 0))
    mask     = torch.from_numpy(np.stack([np.array(b["window"]["mask"], dtype=np.int64) for b in batch], 0)).bool()

    tpl_ids   = torch.full((B, N), 0, dtype=torch.long)
    cand_nums = torch.zeros(B, N, len(batch[0]["candidates"]["cand_nums"][0]), dtype=torch.float32)
    mask_cand = torch.zeros(B, N, dtype=torch.bool)

    have_reg = True; have_cls = True
    y_delta  = torch.zeros(B, N, dtype=torch.float32)
    y_best   = torch.zeros(B, dtype=torch.long)

    for bi, b in enumerate(batch):
        c = b["candidates"]; Nc = len(c["tpl_ids"])
        tpl_ids[bi, :Nc]   = torch.tensor(c["tpl_ids"], dtype=torch.long)
        cand_nums[bi, :Nc] = torch.tensor(c["cand_nums"], dtype=torch.float32)
        mask_cand[bi, :Nc] = True
        if "y_delta" in c and c["y_delta"] is not None:
            y_delta[bi, :Nc] = torch.tensor([v[0] if isinstance(v, list) else float(v) for v in c["y_delta"]],
                                            dtype=torch.float32)
        else:
            have_reg = False
        if "y_best" in c and c["y_best"] is not None:
            y_best[bi] = int(c["y_best"])
        else:
            have_cls = False

    out = {
        "op_ids": op_ids.long(), "type_ids": type_ids.long(), "flag_ids": flag_ids.long(),
        "mem_ids": mem_ids.long(), "kind_ids": kind_ids.long(), "imm_feats": imm_feats.float(),
        "mask": mask,
        "tpl_ids": tpl_ids, "cand_nums": cand_nums, "mask_cand": mask_cand,
        "have_reg": have_reg, "have_cls": have_cls, "y_delta": y_delta, "y_best": y_best
    }
    return out

# ---------------- Training ----------------
def train_loop(args):
    set_seed(args.seed)
    device = torch.device(args.device)

    ds = JSONLSuperopt(args.train)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)

    # small held-out split
    n_val = max(1, int(0.1 * len(ds)))
    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, len(ds)))

    # manual subset
    rows = ds.rows
    train_rows = [rows[i] for i in train_idx]
    val_rows   = [rows[i] for i in val_idx]
    dlt = DataLoader(JSONLSuperoptView(train_rows, ds), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dlv = DataLoader(JSONLSuperoptView(val_rows, ds), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    vocab_sizes = {'opcode': ds.opcode_vocab, 'type': ds.type_vocab,
                   'flag': ds.flag_vocab, 'mem': ds.mem_vocab, 'kind': ds.kind_vocab}

    model = PeepholeCNN(vocab_sizes=vocab_sizes, T=ds.T, K=ds.K,
                        d_model=args.d_model, d_cnum=args.d_cnum, tpl_vocab=args.tpl_vocab).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.device.startswith("cuda")))
    best = float("inf") if args.mode == "reg" else -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0; steps = 0
        for batch in dlt:
            batch = to_device(batch, device)
            with torch.cuda.amp.autocast(enabled=(args.device.startswith("cuda"))):
                W,_ = model.encoder(batch["op_ids"], batch["type_ids"], batch["flag_ids"],
                                    batch["mem_ids"], batch["kind_ids"], batch["imm_feats"], batch["mask"])
                logits = model.scorer(W, batch["tpl_ids"], batch["cand_nums"])  # [B,N]

                if args.mode == "reg" and batch["have_reg"]:
                    diff = (logits - batch["y_delta"])
                    diff = torch.where(batch["mask_cand"], diff, torch.zeros_like(diff))
                    denom = batch["mask_cand"].sum().clamp(min=1)
                    loss = (diff**2).sum()/denom
                else:
                    logits = logits.masked_fill(~batch["mask_cand"], -1e9)
                    loss = F.cross_entropy(logits, batch["y_best"])

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()

            total_loss += float(loss.item()); steps += 1

        # validation
        model.eval()
        with torch.no_grad():
            metric_sum = 0.0; metric_n = 0
            for batch in dlv:
                batch = to_device(batch, device)
                W,_ = model.encoder(batch["op_ids"], batch["type_ids"], batch["flag_ids"],
                                    batch["mem_ids"], batch["kind_ids"], batch["imm_feats"], batch["mask"])
                s = model.scorer(W, batch["tpl_ids"], batch["cand_nums"])
                if args.mode == "reg" and batch["have_reg"]:
                    diff = (s - batch["y_delta"])
                    diff = torch.where(batch["mask_cand"], diff, torch.zeros_like(diff))
                    denom = batch["mask_cand"].sum().clamp(min=1)
                    mse = (diff**2).sum()/denom
                    metric = float(mse.item())
                else:
                    s = s.masked_fill(~batch["mask_cand"], -1e9)
                    acc = (s.argmax(dim=1) == batch["y_best"]).float().mean()
                    metric = float(acc.item())
                metric_sum += metric; metric_n += 1
            val_metric = metric_sum / max(1, metric_n)

        print(f"[Epoch {epoch}] train_loss={total_loss/max(1,steps):.4f}  "
              f"val_{'mse' if args.mode=='reg' else 'acc'}={val_metric:.4f}")

        improved = (val_metric < best) if args.mode=="reg" else (val_metric > best)
        if improved:
            best = val_metric
            torch.save({
                "model": model.state_dict(),
                "vocab_sizes": vocab_sizes,
                "args": vars(args),
                "best_metric": best
            }, args.save)
            print(f"  ↳ saved checkpoint to {args.save}")

class JSONLSuperoptView(Dataset):
    """Views a subset of rows but keeps ds-level metadata (T, K, vocab sizes)."""
    def __init__(self, rows, base: JSONLSuperopt):
        self.rows = rows
        self.T = base.T; self.K = base.K
        self.opcode_vocab = base.opcode_vocab
        self.type_vocab = base.type_vocab
        self.flag_vocab = base.flag_vocab
        self.mem_vocab = base.mem_vocab
        self.kind_vocab = base.kind_vocab
        self.d_cnum = base.d_cnum
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

# ---------------- CLI ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="JSONL file(s) from generator")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mode", choices=["reg","cls"], default="reg")
    ap.add_argument("--tpl_vocab", type=int, default=512)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--d_cnum", type=int, default=2)  # our generator emits [Δinst, Δuops_proxy]
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save", default="ckpt.pt")
    args = ap.parse_args()
    train_loop(args)

if __name__ == "__main__":
    main()
