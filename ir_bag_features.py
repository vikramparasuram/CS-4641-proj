import re
from collections import Counter
from typing import Dict, List, Tuple, Any

OPCODES = [
    "add","sub","mul","udiv","sdiv","urem","srem","shl","lshr","ashr","and","or","xor",
    "alloca","load","store","getelementptr","bitcast",
    "icmp","fcmp","br","phi","ret","call","select","switch",
]
TYPES = ["i1","i8","i16","i32","i64","ptr"]

MEM_OPS  = {"load","store","alloca"}
CF_OPS   = {"br","phi","ret","switch","call"}
ARITH_OPS= {"add","sub","mul","udiv","sdiv","urem","srem","shl","lshr","ashr","and","or","xor"}

# ---- Regexes ----
COMMENT_RE = re.compile(r"\s*;.*$")
OP_RE      = re.compile(r'^\s*(?:[%@]\w+\s*=\s*)?(?P<op>\w+)\b')
TYPE_RE    = re.compile(r'\b(i\d+|ptr|\*)\b', re.I)
LABEL_DEF  = re.compile(r'^\s*%?([\w\.\$]+):\s*$') 
BR_LABELS  = re.compile(r'label\s+%?([\w\.\$]+)', re.I)
META_RE    = re.compile(r'!\b(bb\.id|bb\.global|bb\.funcidx)\b', re.I)

def _strip(line: str) -> str:
    return COMMENT_RE.sub("", line).strip()

def _norm_type(tok: str) -> str:
    tok = tok.lower()
    if tok == "*" or tok == "ptr":
        return "ptr"
    if tok.startswith("i") and tok[1:].isdigit():
        return tok
    return ""

def encode_ir_bag_features(ir_text: str, max_chain_skip_ops: set = None
                           ) -> Tuple[List[float], List[str], Dict[str, Any]]:
    if max_chain_skip_ops is None:
        max_chain_skip_ops = (ARITH_OPS | {"icmp","fcmp","select","bitcast","getelementptr","call"})

    lines = [ln for ln in map(_strip, ir_text.splitlines()) if ln]
    op_counter = Counter()
    type_counter = Counter()

    seen_labels = set()
    current_chain = 0
    max_chain_len = 0
    backedges = 0

    has_phi = False
    has_alloca = False
    has_meta_bb_id = False
    has_meta_bb_global = False
    has_meta_bb_funcidx = False

    def _breaks_chain(opname: str) -> bool:
        if opname is None:
            return True
        if opname in {"br","ret","switch"}:
            return True
        return False

    for ln in lines:
        m = LABEL_DEF.match(ln)
        if m:
            seen_labels.add(m.group(1))

    visited_labels = set()
    for idx, ln in enumerate(lines):
        m_label = LABEL_DEF.match(ln)
        if m_label:
            visited_labels.add(m_label.group(1))
            max_chain_len = max(max_chain_len, current_chain)
            current_chain = 0
            if "bb.id" in ln:
                has_meta_bb_id = True
            if "bb.global" in ln:
                has_meta_bb_global = True
            if "bb.funcidx" in ln:
                has_meta_bb_funcidx = True
            continue

        if "bb.id" in ln:
            has_meta_bb_id = True
        if "bb.global" in ln:
            has_meta_bb_global = True
        if "bb.funcidx" in ln:
            has_meta_bb_funcidx = True

        m = OP_RE.match(ln)
        op = None
        if m:
            op = m.group("op").lower()
            if op in OPCODES:
                op_counter[op] += 1
            else:
                op_counter["<unk>"] += 1

        for t in TYPE_RE.findall(ln):
            nt = _norm_type(t)
            if nt:
                if nt in TYPES:
                    type_counter[nt] += 1
                else:
                    type_counter["other"] += 1

        if op == "phi":
            has_phi = True
        if op == "alloca":
            has_alloca = True

        if op == "br":
            lbls = BR_LABELS.findall(ln)
            for lb in lbls:
                if lb in visited_labels:
                    backedges += 1

        if _breaks_chain(op):
            max_chain_len = max(max_chain_len, current_chain)
            current_chain = 0
        else:
            if op in max_chain_skip_ops:
                current_chain += 1
            else:
                max_chain_len = max(max_chain_len, current_chain)
                current_chain = 0

    max_chain_len = max(max_chain_len, current_chain)

    total_ops = sum(v for k, v in op_counter.items() if k != "<unk>") + op_counter.get("<unk>", 0)
    cf_ops = sum(op_counter.get(k, 0) for k in CF_OPS)
    mem_ops = sum(op_counter.get(k, 0) for k in MEM_OPS)
    arith_ops = sum(op_counter.get(k, 0) for k in ARITH_OPS)

    denom = max(1, total_ops)
    ratio_cf = cf_ops / denom
    ratio_mem = mem_ops / denom
    ratio_arith = arith_ops / denom

    header: List[str] = []
    vector: List[float] = []
    feats: Dict[str, Any] = {}

    for op in OPCODES + ["<unk>"]:
        header.append(f"op_{op}")
        val = float(op_counter.get(op, 0))
        vector.append(val)
        feats[f"op_{op}"] = val

    for tp in TYPES + ["other"]:
        header.append(f"type_{tp}")
        val = float(type_counter.get(tp, 0))
        vector.append(val)
        feats[f"type_{tp}"] = val

    agg_pairs = [
        ("total_ops", total_ops),
        ("cf_ops", cf_ops),
        ("mem_ops", mem_ops),
        ("arith_ops", arith_ops),
        ("ratio_cf", ratio_cf),
        ("ratio_mem", ratio_mem),
        ("ratio_arith", ratio_arith),
        ("backedges", backedges),
        ("max_chain_len", max_chain_len),
        ("has_phi", 1.0 if has_phi else 0.0),
        ("has_alloca", 1.0 if has_alloca else 0.0),
        ("has_meta_bb_id", 1.0 if has_meta_bb_id else 0.0),
        ("has_meta_bb_global", 1.0 if has_meta_bb_global else 0.0),
        ("has_meta_bb_funcidx", 1.0 if has_meta_bb_funcidx else 0.0),
    ]
    for k, v in agg_pairs:
        header.append(k)
        vector.append(float(v))
        feats[k] = v

    return vector, header, feats

def encode_many_to_csv(ir_texts: List[str], out_csv_path: str) -> Tuple[List[List[float]], List[str]]:
    """
    ir_texts: list of raw IR strings (each row = one sample)
    out_csv_path: destination CSV
    """
    rows: List[List[float]] = []
    header: List[str] = []
    for i, txt in enumerate(ir_texts):
        vec, hdr, _ = encode_ir_bag_features(txt)
        if not header:
            header = hdr
        rows.append(vec)
    # write CSV
    import csv
    with open(out_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return rows, header
