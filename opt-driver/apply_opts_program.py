import os
from uuid import uuid4
import tempfile
from typing import List, Tuple
import subprocess

def run_cmd(cmd: List[str], input_text: str=None, timeout: int=120) -> Tuple[int,str,str]:
    try:
        p = subprocess.run(cmd, input=input_text.encode('utf-8') if input_text else None,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)
        return p.returncode, p.stdout.decode('utf-8', errors='ignore'), p.stderr.decode('utf-8', errors='ignore')
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired as e:
        return 124, "", f"timeout: {e}"

def assemble_and_mca(ll_path: str, mcpu: str) -> float:
    with tempfile.TemporaryDirectory() as td:
        s_path  = os.path.join(td, "tmp.s")
        rc, out, err = run_cmd(["llc", "-mcpu="+mcpu, ll_path, "-o", s_path])
        if rc != 0:
            return float("inf")
        rc, mca_out, mca_err = run_cmd(["llvm-mca", "-mcpu="+mcpu], input_text=open(s_path,"r").read())
        if rc != 0:
            return float("inf")
        m = re.search(r"Total Cycles:\s*([0-9]+(?:\.[0-9]+)?)", mca_out)
        if not m:
            m = re.search(r"Block throughput:\s*([0-9]+(?:\.[0-9]+)?)", mca_out)
        return float(m.group(1)) if m else float("inf")


def apply_pass(file: str, pass_list: str, global_bb_ind, start, end, out: str = 'out.ll'):
    taggedLL = f'{uuid4()}.ll'
    os.system(f"opt -load-pass-plugin=./libassign_bbid.so -passes=assign-bbid -S {file} -o {taggedLL}")
    os.system(f"""
    opt -load-pass-plugin=./libapply_peeps.so \
           -passes=apply-peeps \
            -peep-allow={pass_list} \
            -bb-id={global_bb_ind} \
            -row-idx-start={start} \
            -row-idx-end={end} \
            -peep-tag=     \
            -S {taggedLL} -o {out}
    """)

    out = uuid4()

    os.system(
    f"""
    opt -load-pass-plugin=./dump_ir_slice.so \
        -passes=dump-ir-slice \
        -bb-id={global_bb_ind} -row-idx-start={start} -row-idx-end={end} \
        -S {taggedLL} -o {out}
    """)

    with open(str(out)) as f:
        tgtY = f.read()
    after = assemble_and_mca('out.ll', 'help')
    before = assemble_and_mca(file, 'help')
    os.remove(str(out))
    os.remove(taggedLL)
    os.remove('out.ll')
    return tgtY, before, after


_, x, y = apply_pass('../ll/arith.ll', 'mul2shl', global_bb_ind=0, start=0, end=10)
