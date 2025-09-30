# pip install llvmlite numpy
from __future__ import annotations
import math, re
from typing import List, Dict, Tuple, Any
import numpy as np
import llvmlite.binding as llvm

# ---------- Configuration ----------
T = 7        # window length (instructions)
K = 3        # max operands per instruction
PAD = "<PAD>"

# Small vocab buckets
TYPE_BUCKETS = ["i1","i8","i16","i32","i64","fp16","fp32","fp64","vec","other", PAD]
MEM_CLASS = ["none","load","store","call","gep","atomic", PAD]
OPERAND_KIND = ["reg","imm","global","block","label","mem", PAD]
FLAG_BUCKET = ["none","wrap","fast","other", PAD]

def bucket_type(ty: str) -> str:
    s = ty.lower()
    if s.startswith("i"): 
        try:
            bw = int(s[1:])
            if bw in (1,8,16,32,64): return f"i{bw}"
            return "i64" if bw>64 else "i32"
        except: pass
    if "vector" in s or s.startswith("<"): return "vec"
    if s in ("half","fp16"): return "fp16"
    if s in ("float","fp32"): return "fp32"
    if s in ("double","fp64"): return "fp64"
    return "other"

def bucket_flags(opcode: str, inst_str: str) -> str:
    # crude but useful: look for NUW/NSW/fast-math flags
    f = inst_str
    if "fast" in f: return "fast"
    if "nuw" in f or "nsw" in f: return "wrap"
    return "none"

def mem_class(opcode: str) -> str:
    if opcode == "load": return "load"
    if opcode == "store": return "store"
    if opcode == "call": return "call"
    if opcode == "getelementptr": return "gep"
    if "atomic" in opcode: return "atomic"
    return "none"

def is_pow2(n: int) -> int:
    n = abs(n)
    return 1 if n>0 and (n & (n-1))==0 else 0

def popcnt64(n: int) -> int:
    return bin(n & ((1<<64)-1)).count("1")

def imm_summary(val: int) -> Tuple[int,int,int,int]:
    # (is_pow2, log2abs_clip, popcnt, is_small)
    if val is None: return (0,0,0,0)
    lp = max(0, abs(val)).bit_length()-1 if val!=0 else 0
    return (is_pow2(val), min(lp, 63), popcnt64(val), 1 if -8<=val<=8 else 0)

def kind_of_operand(op) -> str:
    # llvmlite IR objects vary; we’ll rely on their repr
    s = str(op)
    if hasattr(op, "constant") and getattr(op, "constant", False): return "imm"
    if re.match(r"^@[\w\.\$]+", s): return "global"
    if re.match(r"^%|^\".*\"$", s): return "reg"  # SSA or string labels
    if "blockaddress" in s or "label" in s: return "label"
    return "reg"

# Build dynamic opcode vocabulary (extend as you parse)
class Vocab:
    def __init__(self):
        self.op2id = {PAD:0}
        self.id2op = [PAD]
    def get(self, op: str) -> int:
        if op not in self.op2id:
            self.op2id[op] = len(self.id2op)
            self.id2op.append(op)
        return self.op2id[op]

# Fixed vocabs -> id
TYPE2ID = {t:i for i,t in enumerate(TYPE_BUCKETS)}
MEM2ID  = {m:i for i,m in enumerate(MEM_CLASS)}
OK2ID   = {k:i for i,k in enumerate(OPERAND_KIND)}
FLG2ID  = {f:i for i,f in enumerate(FLAG_BUCKET)}

def _stdz(x, mean, std):
    return (x - mean)/std if std>0 else x

def parse_module(ir_text: str):
# [patched out]
#     llvm.initialize(); llvm.initialize_native_target(); llvm.initialize_native_asmprinter()
    mod = llvm.parse_assembly(ir_text); mod.verify()
    return mod

def extract_instrs(func) -> List[Dict[str,Any]]:
    feats = []
    for bb in func.blocks:
        for ins in bb.instructions:
            opcode = ins.opcode
            ty = bucket_type(str(ins.type))
            flag = bucket_flags(opcode, str(ins))
            mc = mem_class(opcode)

            # operands (truncate/pad to K)
            kinds, imms = [], []
            ops = list(ins.operands)[:K]
            for op in ops:
                k = kind_of_operand(op); kinds.append(k if k in OK2ID else "reg")
                # immediate summaries if constant int
                vv = None
                try:
                    vv = int(str(op))
                except: pass
                imms.append(imm_summary(vv) if k=="imm" and vv is not None else imm_summary(None))
            while len(kinds)<K: 
                kinds.append(PAD); imms.append(imm_summary(None))

            feats.append({
                "opcode": opcode,
                "type_bucket": ty,
                "flag_bucket": flag,
                "mem_class": mc,
                "operand_kinds": kinds,        # length K
                "imm_summaries": imms,         # length K of tuples
                "raw_str": str(ins),
            })
    return feats

def windows(feats: List[Dict[str,Any]], T: int) -> List[List[Dict[str,Any]]]:
    if not feats: return []
    if len(feats) < T:
        # single padded window
        pad = {"opcode":PAD,"type_bucket":PAD,"flag_bucket":PAD,"mem_class":PAD,
               "operand_kinds":[PAD]*K,"imm_summaries":[imm_summary(None)]*K,"raw_str":PAD}
        return [feats + [pad]*(T-len(feats))]
    return [feats[i:i+T] for i in range(0, len(feats)-T+1)]

def llvm_ir_to_embedding(ir_text: str, T_: int = T, K_: int = K):
    """
    Convert LLVM IR text to fixed-shape NumPy arrays per sliding window.
    Returns a dict of arrays:
      - op_ids:        [N, T]
      - type_ids:      [N, T]
      - flag_ids:      [N, T]
      - mem_ids:       [N, T]
      - kind_ids:      [N, T, K]
      - imm_feats:     [N, T, K, 4]    (is_pow2, log2abs_clip, popcnt, is_small)
      - mask:          [N, T]          (1=real token, 0=pad)
      - meta:          list with (function_name, window_start_index)
    """
    mod = parse_module(ir_text)
    op_vocab = Vocab()

    all_op_ids, all_ty_ids, all_flag_ids, all_mem_ids = [], [], [], []
    all_kind_ids, all_imm_feats, all_mask, meta = [], [], [], []

    for f in mod.functions:
        if f.is_declaration or not f.blocks: continue
        feat_list = extract_instrs(f)
        wins = windows(feat_list, T_)
        for wi, win in enumerate(wins):
            op_ids = np.zeros((T_,), dtype=np.int32)
            ty_ids = np.zeros((T_,), dtype=np.int32)
            fl_ids = np.zeros((T_,), dtype=np.int32)
            mc_ids = np.zeros((T_,), dtype=np.int32)
            kd_ids = np.zeros((T_, K_), dtype=np.int32)
            im_arr = np.zeros((T_, K_, 4), dtype=np.float32)
            msk    = np.zeros((T_,), dtype=np.int32)

            for t, inst in enumerate(win):
                op_ids[t] = op_vocab.get(inst["opcode"])
                ty_ids[t] = TYPE2ID.get(inst["type_bucket"], TYPE2ID[PAD])
                fl_ids[t] = FLG2ID.get(inst["flag_bucket"], FLG2ID[PAD])
                mc_ids[t] = MEM2ID.get(inst["mem_class"], MEM2ID[PAD])
                msk[t]    = 0 if inst["opcode"]==PAD else 1

                for k in range(K_):
                    kd_ids[t,k] = OK2ID.get(inst["operand_kinds"][k], OK2ID[PAD])
                    im_arr[t,k,:] = np.array(inst["imm_summaries"][k], dtype=np.float32)

            all_op_ids.append(op_ids)
            all_ty_ids.append(ty_ids)
            all_flag_ids.append(fl_ids)
            all_mem_ids.append(mc_ids)
            all_kind_ids.append(kd_ids)
            all_imm_feats.append(im_arr)
            all_mask.append(msk)
            meta.append((f.name, wi))

    if not all_op_ids:
        # produce a single PAD window if nothing parsed
        op_ids = np.zeros((T_,), dtype=np.int32)
        ty_ids = np.full((T_,), TYPE2ID[PAD], dtype=np.int32)
        fl_ids = np.full((T_,), FLG2ID[PAD], dtype=np.int32)
        mc_ids = np.full((T_,), MEM2ID[PAD], dtype=np.int32)
        kd_ids = np.full((T_, K_), OK2ID[PAD], dtype=np.int32)
        im_arr = np.zeros((T_, K_, 4), dtype=np.float32)
        msk    = np.zeros((T_,), dtype=np.int32)
        all_op_ids, all_ty_ids, all_flag_ids = [op_ids],[ty_ids],[fl_ids]
        all_mem_ids, all_kind_ids, all_imm_feats, all_mask = [mc_ids],[kd_ids],[im_arr],[msk]
        meta = [("empty",0)]

    # Stack
    op_ids  = np.stack(all_op_ids, axis=0)
    ty_ids  = np.stack(all_ty_ids, axis=0)
    fl_ids  = np.stack(all_flag_ids, axis=0)
    mc_ids  = np.stack(all_mem_ids, axis=0)
    kd_ids  = np.stack(all_kind_ids, axis=0)
    im_arr  = np.stack(all_imm_feats, axis=0)
    mask    = np.stack(all_mask, axis=0)

    return {
        "op_ids":   op_ids,        # [N,T]
        "type_ids": ty_ids,        # [N,T]
        "flag_ids": fl_ids,        # [N,T]
        "mem_ids":  mc_ids,        # [N,T]
        "kind_ids": kd_ids,        # [N,T,K]
        "imm_feats":im_arr,        # [N,T,K,4]
        "mask":     mask,          # [N,T]
        "meta":     meta,          # list of (func, window_index)
        "opcode_vocab": { "stoi": op_vocab.op2id, "itos": op_vocab.id2op },
        "config": {"T":T_, "K":K_}
    }
