import re
from collections import Counter
from typing import Dict, List, Tuple, Any

# ---- Configurable vocab ----
OPCODES = [
    # arithmetic / bitwise
    "add","sub","mul","udiv","sdiv","urem","srem","shl","lshr","ashr","and","or","xor",
    # memory
    "alloca","load","store","getelementptr","bitcast",
    # control-flow
    "icmp","fcmp","br","phi","ret","call","select","switch",
]
TYPES = ["i1","i8","i16","i32","i64","ptr"]  # extend if you need more (i128, float types, etc.)

MEM_OPS  = {"load","store","alloca"}
CF_OPS   = {"br","phi","ret","switch","call"}  # treat call as cf-ish if calls affect structure
ARITH_OPS= {"add","sub","mul","udiv","sdiv","urem","srem","shl","lshr","ashr","and","or","xor"}

# ---- Regexes ----
COMMENT_RE = re.compile(r"\s*;.*$")                              # strip comments
OP_RE      = re.compile(r'^\s*(?:[%@]\w+\s*=\s*)?(?P<op>\w+)\b')  # opcode at start
TYPE_RE    = re.compile(r'\b(i\d+|ptr|\*)\b', re.I)
LABEL_DEF  = re.compile(r'^\s*%?([\w\.\$]+):\s*$')                # "foo:" / "%foo:"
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
    """
    Parameters
    ----------
    ir_text : str
        Raw LLVM IR (single function or whole module is fine).
    max_chain_skip_ops : set
        Ops that *do not* break a straight-line chain. If None, uses default.

    Returns
    -------
    vector : List[float]   - fixed order numeric vector
    header : List[str]     - feature names aligned with vector
    feats  : Dict[str,Any] - raw feature dict for inspection
    """
    if max_chain_skip_ops is None:
        # Straight-line chain continues through these (pure SSA-ish)
        max_chain_skip_ops = (ARITH_OPS | {"icmp","fcmp","select","bitcast","getelementptr","call"})

    lines = [ln for ln in map(_strip, ir_text.splitlines()) if ln]
    op_counter = Counter()
    type_counter = Counter()

    # Block/flow tracking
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
        # Chain breaks on explicit cf terminators, labels, and memory ops (you can tweak this)
        if opname is None:
            return True
        if opname in {"br","ret","switch"}:
            return True
        return False

    # First pass: collect label definitions for backedge detection window
    for ln in lines:
        m = LABEL_DEF.match(ln)
        if m:
            seen_labels.add(m.group(1))

    # Second pass: compute features
    # For backedges: when we see a branch to a label that appears *earlier* in the text,
    # count it as a backedge (simple heuristic).
    visited_labels = set()  # labels encountered in order
    for idx, ln in enumerate(lines):
        # label definition?
        m_label = LABEL_DEF.match(ln)
        if m_label:
            visited_labels.add(m_label.group(1))
            # label starts a new chain
            max_chain_len = max(max_chain_len, current_chain)
            current_chain = 0
            # metadata on same line?
            if "bb.id" in ln:
                has_meta_bb_id = True
            if "bb.global" in ln:
                has_meta_bb_global = True
            if "bb.funcidx" in ln:
                has_meta_bb_funcidx = True
            continue

        # metadata flags if present anywhere
        if "bb.id" in ln:
            has_meta_bb_id = True
        if "bb.global" in ln:
            has_meta_bb_global = True
        if "bb.funcidx" in ln:
            has_meta_bb_funcidx = True

        # opcode
        m = OP_RE.match(ln)
        op = None
        if m:
            op = m.group("op").lower()
            if op in OPCODES:
                op_counter[op] += 1
            else:
                # you can keep a bucket for unknown ops if you like
                op_counter["<unk>"] += 1

        # types
        for t in TYPE_RE.findall(ln):
            nt = _norm_type(t)
            if nt:
                if nt in TYPES:
                    type_counter[nt] += 1
                else:
                    type_counter["other"] += 1  # optional bucket

        # booleans
        if op == "phi":
            has_phi = True
        if op == "alloca":
            has_alloca = True

        # backedge heuristic
        if op == "br":
            # collect all branch labels referenced on the same line
            lbls = BR_LABELS.findall(ln)
            # backedge if target label was encountered earlier in the text order
            for lb in lbls:
                if lb in visited_labels:
                    backedges += 1

        # chain length
        if _breaks_chain(op):
            max_chain_len = max(max_chain_len, current_chain)
            current_chain = 0
        else:
            if op in max_chain_skip_ops:
                current_chain += 1
            else:
                # conservative: memory ops / others break the chain
                max_chain_len = max(max_chain_len, current_chain)
                current_chain = 0

    max_chain_len = max(max_chain_len, current_chain)

    # Aggregate groups
    total_ops = sum(v for k, v in op_counter.items() if k != "<unk>") + op_counter.get("<unk>", 0)
    cf_ops = sum(op_counter.get(k, 0) for k in CF_OPS)
    mem_ops = sum(op_counter.get(k, 0) for k in MEM_OPS)
    arith_ops = sum(op_counter.get(k, 0) for k in ARITH_OPS)

    denom = max(1, total_ops)
    ratio_cf = cf_ops / denom
    ratio_mem = mem_ops / denom
    ratio_arith = arith_ops / denom

    # ---- Build flat vector in a fixed order ----
    header: List[str] = []
    vector: List[float] = []
    feats: Dict[str, Any] = {}

    # 1) Opcode counts (fixed order per OPCODES + optional <unk>)
    for op in OPCODES + ["<unk>"]:
        header.append(f"op_{op}")
        val = float(op_counter.get(op, 0))
        vector.append(val)
        feats[f"op_{op}"] = val

    # 2) Type counts
    for tp in TYPES + ["other"]:
        header.append(f"type_{tp}")
        val = float(type_counter.get(tp, 0))
        vector.append(val)
        feats[f"type_{tp}"] = val

    # 3) Aggregates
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

# --------- Convenience: encode many IR blobs and write CSV ----------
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
