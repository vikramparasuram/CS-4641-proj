
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os, sys, json, argparse, subprocess, tempfile, re
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np

# Try to import the user's featurizer
sys.path.append("/mnt/data")
fe = None
try:
    import parser as fe  # expects llvm_ir_to_embedding, parse_module, etc.
except Exception as _fe_err:
    fe = None

# ---------------- Configuration ----------------
DEFAULT_T = 7
DEFAULT_K = 3

UOPS = {
    "add":1,"sub":1,"and":1,"or":1,"xor":1,"icmp":1,"select":1,"shl":1,"lshr":1,"ashr":1,
    "mul":3,"udiv":8,"sdiv":8,"urem":8,"srem":8,
    "load":4,"store":4,"call":10,"getelementptr":2,
    "fadd":2,"fsub":2,"fmul":3,"fdiv":10,"frem":10,
}

TEMPLATE_VOCAB = {
    "noop": 0,
    "after_pipeline": 1,   # generic "what LLVM produced"
}

# ---------------- Subprocess helpers ----------------
def run_cmd(cmd: List[str], input_text: str=None, timeout: int=120) -> Tuple[int,str,str]:
    try:
        p = subprocess.run(cmd, input=input_text.encode('utf-8') if input_text else None,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)
        return p.returncode, p.stdout.decode('utf-8', errors='ignore'), p.stderr.decode('utf-8', errors='ignore')
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired as e:
        return 124, "", f"timeout: {e}"

def have_tool(name: str) -> bool:
    rc, _, _ = run_cmd([name, "--version"])
    return rc == 0

# ---------------- Minimal fallback featurizer ----------------
def minimal_featurize(ir_text: str, T: int, K: int):
    import llvmlite.binding as llvm
    mod = llvm.parse_assembly(ir_text); mod.verify()

    # Collect instructions per function
    def fn_instrs(f):
        return [i for bb in f.blocks for i in bb.instructions]

    windows = []
    for f in mod.functions:
        if f.is_declaration or not f.blocks: continue
        instrs = fn_instrs(f)
        if len(instrs) < T: continue
        for i in range(0, len(instrs) - T + 1):
            win = instrs[i:i+T]
            windows.append((f.name, i, win))

    N = len(windows)
    if N == 0:
        return {
            "op_ids": np.zeros((0, T), np.int32),
            "type_ids": np.zeros((0, T), np.int32),
            "flag_ids": np.zeros((0, T), np.int32),
            "mem_ids": np.zeros((0, T), np.int32),
            "kind_ids": np.zeros((0, T, K), np.int32),
            "imm_feats": np.zeros((0, T, K, 4), np.float32),
            "mask": np.zeros((0, T), np.int32),
            "meta": [],
            "opcode_vocab": {"stoi": {"<PAD>":0}, "itos": ["<PAD>"]},
            "config": {"T": T, "K": K}
        }

    opcode_vocab = {"<PAD>": 0}
    def op_id(op):
        if op not in opcode_vocab:
            opcode_vocab[op] = len(opcode_vocab)
        return opcode_vocab[op]

    op_ids   = np.zeros((N, T), np.int32)
    type_ids = np.zeros((N, T), np.int32)
    flag_ids = np.zeros((N, T), np.int32)
    mem_ids  = np.zeros((N, T), np.int32)
    kind_ids = np.zeros((N, T, K), np.int32)
    imm_feats= np.zeros((N, T, K, 4), np.float32)
    mask     = np.ones((N, T), np.int32)
    meta     = []

    for idx, (fn, wi, win) in enumerate(windows):
        for t, inst in enumerate(win):
            op_ids[idx, t] = op_id(inst.opcode)
        meta.append((fn, wi))

    return {
        "op_ids": op_ids,
        "type_ids": type_ids,
        "flag_ids": flag_ids,
        "mem_ids": mem_ids,
        "kind_ids": kind_ids,
        "imm_feats": imm_feats,
        "mask": mask,
        "meta": meta,
        "opcode_vocab": {"stoi": opcode_vocab, "itos": sorted(opcode_vocab, key=lambda k: opcode_vocab[k])},
        "config": {"T": T, "K": K}
    }

def safe_featurize(ir_text: str, T: int, K: int):
    # Try user's featurizer first
    if fe is not None and hasattr(fe, "llvm_ir_to_embedding"):
        try:
            batch = fe.llvm_ir_to_embedding(ir_text, T_=T, K_=K)
            return batch, None
        except Exception as e:
            # Fall through to minimal
            batch = minimal_featurize(ir_text, T, K)
            return batch, e
    else:
        batch = minimal_featurize(ir_text, T, K)
        return batch, RuntimeError("parser.py not importable")

# ---------------- IR utilities ----------------
def list_instructions(mod) -> Dict[str, List[Any]]:
    out = {}
    for f in mod.functions:
        if f.is_declaration or not f.blocks: continue
        ins = []
        for bb in f.blocks:
            for i in bb.instructions:
                ins.append(i)
        out[f.name] = ins
    return out

def window_slices(instrs: List[Any], T: int) -> List[Tuple[int,int]]:
    if len(instrs) < T: return []
    return [(i, i+T) for i in range(0, len(instrs)-T+1)]

def instr_repr(inst) -> str:
    return f"{inst.opcode} {str(inst)}"

def cost_instcount(instrs: List[Any]) -> int:
    return len(instrs)

def cost_uops(instrs: List[Any]) -> int:
    return sum(UOPS.get(i.opcode, 1) for i in instrs)

def assemble_and_mca(ir_text: str, func_name: str, mcpu: str) -> float:
    with tempfile.TemporaryDirectory() as td:
        ll_path = os.path.join(td, "tmp.ll")
        s_path  = os.path.join(td, "tmp.s")
        with open(ll_path, "w") as f:
            f.write(ir_text)
        rc, out, err = run_cmd(["llc", "-mcpu="+mcpu, f"-function={func_name}", ll_path, "-o", s_path])
        print(err)
        if rc != 0:
            return float("inf")
        rc, mca_out, mca_err = run_cmd(["llvm-mca", "-mcpu="+mcpu], input_text=open(s_path,"r").read())
        if rc != 0:
            return float("inf")
        m = re.search(r"Total Cycles:\s*([0-9]+(?:\.[0-9]+)?)", mca_out)
        if not m:
            m = re.search(r"Block throughput:\s*([0-9]+(?:\.[0-9]+)?)", mca_out)
        return float(m.group(1)) if m else float("inf")

# ---------------- Candidate mining via opt pipeline ----------------
def run_opt_pipeline(ir_text: str, passes: str) -> str:
    rc, out, err = run_cmd(["opt", "-S", f"-passes={passes}"], input_text=ir_text)
    if rc != 0:
        raise RuntimeError(f"opt failed: {err[:200]}")
    return out

def extract_changed_windows(ir_before: str, ir_after: str, T: int) -> List[Dict[str,Any]]:
    import llvmlite.binding as llvm
    mod_b = llvm.parse_assembly(ir_before); mod_b.verify()
    mod_a = llvm.parse_assembly(ir_after);  mod_a.verify()

    def list_ins(mod):
        out = {}
        for f in mod.functions:
            if f.is_declaration or not f.blocks: continue
            v = []
            for bb in f.blocks:
                for i in bb.instructions:
                    v.append(i)
            out[f.name] = v
        return out

    ins_b = list_ins(mod_b)
    ins_a = list_ins(mod_a)

    changes = []
    for fname, seq_b in ins_b.items():
        if fname not in ins_a: continue
        seq_a = ins_a[fname]
        wins_b = window_slices(seq_b, T)
        wins_a = window_slices(seq_a, T)
        L = min(len(wins_b), len(wins_a))
        for idx in range(L):
            b_start, b_end = wins_b[idx]
            a_start, a_end = wins_a[idx]
            wb = seq_b[b_start:b_end]
            wa = seq_a[a_start:a_end]
            tb = " | ".join(instr_repr(i) for i in wb)
            ta = " | ".join(instr_repr(i) for i in wa)
            if tb != ta:
                changes.append({
                    "func": fname,
                    "win_idx": idx,
                    "before_instrs": wb,
                    "after_instrs": wa,
                })
    return changes

# ---------------- JSON building ----------------
def build_json_samples(ir_before: str, ir_after: str, T: int, K: int, label_mode: str, mcpu: str) -> Tuple[List[Dict[str,Any]], int]:
    batch, fe_err = safe_featurize(ir_before, T, K)
    if fe_err is not None:
        print(f"[warn] featurizer failed, using minimal fallback: {fe_err}", file=sys.stderr)
    opcode_vocab_size = len(batch["opcode_vocab"]["itos"])

    changes = extract_changed_windows(ir_before, ir_after, T)

    # Build (func, local_win_idx) -> global window index map for BEFORE
    import llvmlite.binding as llvm
    mod_b = llvm.parse_assembly(ir_before); mod_b.verify()
    global_win_map = {}
    counter = 0
    for f in mod_b.functions:
        if f.is_declaration or not f.blocks: continue
        instrs = [i for bb in f.blocks for i in bb.instructions]
        for local_idx, _ in enumerate(window_slices(instrs, T)):
            global_win_map[(f.name, local_idx)] = counter
            counter += 1

    samples = []
    for ch in changes:
        func = ch["func"]; wi = ch["win_idx"]
        if (func, wi) not in global_win_map:
            continue
        gidx = global_win_map[(func, wi)]

        w = {
            "op_ids":   batch["op_ids"][gidx].tolist(),
            "type_ids": batch["type_ids"][gidx].tolist(),
            "flag_ids": batch["flag_ids"][gidx].tolist(),
            "mem_ids":  batch["mem_ids"][gidx].tolist(),
            "kind_ids": batch["kind_ids"][gidx].tolist(),
            "imm_feats":batch["imm_feats"][gidx].tolist(),
            "mask":     batch["mask"][gidx].tolist(),
            "meta": {"func": func, "win_idx": wi}
        }

        if label_mode == "instcount":
            c_before = len(ch["before_instrs"])
            c_after  = len(ch["after_instrs"])
        elif label_mode == "uops":
            c_before = sum(UOPS.get(i.opcode, 1) for i in ch["before_instrs"])
            c_after  = sum(UOPS.get(i.opcode, 1) for i in ch["after_instrs"])
        elif label_mode == "mca":
            c_before = assemble_and_mca(ir_before, func, mcpu)
            c_after  = assemble_and_mca(ir_after,  func, mcpu)
        else:
            raise ValueError("Unknown label mode")

        y_delta = float(c_before - c_after)
        delta_inst = float(len(ch["before_instrs"]) - len(ch["after_instrs"]))
        delta_uops = float(sum(UOPS.get(i.opcode, 1) for i in ch["before_instrs"]) -
                           sum(UOPS.get(i.opcode, 1) for i in ch["after_instrs"]))

        tpl_ids   = [TEMPLATE_VOCAB["noop"], TEMPLATE_VOCAB["after_pipeline"]]
        cand_nums = [[0.0, 0.0], [delta_inst, delta_uops]]
        mask_cand = [1, 1]
        y_list    = [[0.0], [y_delta]]
        y_best    = int(1 if y_delta > 0.0 else 0)

        samples.append({
            "window": w,
            "candidates": {
                "tpl_ids": tpl_ids,
                "cand_nums": cand_nums,
                "mask_cand": mask_cand,
                "y_delta": y_list,
                "y_best": y_best
            }
        })

    return samples, opcode_vocab_size

# ---------------- IO & orchestrator ----------------
def read_text(p: str) -> str:
    with open(p, "r") as f:
        return f.read()

def gather_ll(path: str, recursive: bool) -> List[str]:
    P = Path(path)
    if P.is_file() and P.suffix == ".ll":
        return [str(P)]
    files = []
    if P.is_dir():
        it = P.rglob("*.ll") if recursive else P.glob("*.ll")
        for q in it:
            files.append(str(q))
    return files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir", required=True, help=".ll file or directory")
    ap.add_argument("--out", required=True, help="Output JSONL")
    ap.add_argument("--passes", default="instcombine,simplifycfg", help="Pass pipeline for opt")
    ap.add_argument("--T", type=int, default=DEFAULT_T, help="Window length")
    ap.add_argument("--K", type=int, default=DEFAULT_K, help="Max operands per instruction for featurizer")
    ap.add_argument("--recursive", action="store_true", help="Recurse directory for .ll files")
    ap.add_argument("--label", choices=["instcount","uops","mca"], default="mca", help="Labeling metric")
    ap.add_argument("--mcpu", default="raptorlake", help="Target CPU for llvm-mca (when --label mca)")
    args = ap.parse_args()

    ll_files = gather_ll(args.ir, args.recursive)
    if not ll_files:
        print("No .ll files found", file=sys.stderr); sys.exit(1)

    all_samples: List[Dict[str,Any]] = []
    vocab_max = 1

    for p in ll_files:
        ir_before = read_text(p)
        try:
            ir_after = run_opt_pipeline(ir_before, args.passes)
        except Exception as e:
            print(f"[skip] opt failed on {p}: {e}", file=sys.stderr)
            continue
        try:
            samples, vocab_sz = build_json_samples(ir_before, ir_after, args.T, args.K, args.label, args.mcpu)
        except Exception as e:
            print(f"[skip] failed to build samples for {p}: {e}", file=sys.stderr)
            continue
        all_samples.extend(samples)
        vocab_max = max(vocab_max, vocab_sz)

    if not all_samples:
        print("No samples produced. Try lowering T or changing passes.", file=sys.stderr)
        sys.exit(2)

    with open(args.out, "w") as f:
        for s in all_samples:
            f.write(json.dumps(s)+"\n")

    print(f"Wrote {len(all_samples)} windows with candidates to {args.out}")
    print(f"(observed opcode_vocab size ≈ {vocab_max})")

if __name__ == "__main__":
    main()
