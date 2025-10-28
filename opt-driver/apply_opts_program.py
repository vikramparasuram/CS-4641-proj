import os
from uuid import uuid4
import tempfile
from typing import List, Tuple
import subprocess
import json


class OutOfBlockException(Exception):
    pass

class OutOfProgramException(Exception):
    pass


def assemble_and_mca(file: str, outFile, metric= 'TotalCycles'):
    os.system(f'llc -O0 -mtriple=aarch64-unknown-linux-gnu -filetype=asm \'{file}\' -o {outFile}')
    os.system(' '.join(['llvm-mca', '-mcpu=apple-m2', '-mtriple=aarch64-unknown-linux-gnu', '--json', outFile, '>', 'tmp.frag']))

    with open('tmp.frag') as f:
        info = json.load(f)
    os.remove('tmp.frag')
    out = 0
    for c in info['CodeRegions']:
        out += c['SummaryView'][metric]
    os.remove(outFile)
    return out


def apply_pass(file: str, pass_list: str, global_bb_ind, start, end, out: str = 'out.ll'):
    taggedLL = f'{uuid4()}.ll'
    os.system(f"opt -load-pass-plugin=/opt/mypass/libassign_bbid.so -passes=assign-bbid -S '{file}' -o {taggedLL}")
    pid = os.system(f"""
    opt -load-pass-plugin=/opt/mypass/libapply_peeps.so \
           -passes=apply-peeps \
            -peep-allow={pass_list} \
            -bb-id={global_bb_ind} \
            -row-idx-start={start} \
            -row-idx-end={end} \
            -peep-tag=     \
            -S {taggedLL} -o {out}
    """)

    if (os.WEXITSTATUS(pid) == 64):
        raise OutOfBlockException
    elif (os.WEXITSTATUS(pid) == 128):
        raise OutOfProgramException

    out = uuid4()

    with open(f'{out}.ll.frag', 'w'):
        pass

    os.system(
    f"""
    opt -load-pass-plugin=/opt/mypass/dump_ir_slice.so \
        -passes=dump-ir-slice \
        -bb-id={global_bb_ind} -row-idx-start={start} -row-idx-end={end} \
        -S {taggedLL} -o {out}.ll > {out}.ll.frag
    """)

    with open(str(out) + '.ll.frag') as f:
        tgtY = f.read()
    after = assemble_and_mca('out.ll', 'after.s')
    before = assemble_and_mca(file, 'before.s')
    os.remove(str(out) + '.ll.frag')
    os.remove(str(out) + '.ll')
    os.remove(taggedLL)
    os.remove('out.ll')
    return tgtY, before, after


if (__name__ == '__main__'):
    opts = ['mul2shl','andmask2trunc','add0','xor_self_zero']


    for opt in opts:
        tgtY, before, after = apply_pass('../ll/loop.ll', 'mul2shl', global_bb_ind=100, start=0, end=0)
