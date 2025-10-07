from typing import List, Optional
from pathlib import Path
from apply_opts_program import apply_pass, OutOfBlockException, OutOfProgramException
import os


class OptDriver:
    def __init__(self, actions: List[str], store_path: str, dir_prefix: str = '/', window_size: int = 5):
        self.actions = actions
        self.window_size = window_size

        self.dir_prefix = Path(dir_prefix)
        self.store_path = store_path

    def act(self, action: str, file: str, bb_ind: int, start: int):
        f = self.dir_prefix / file
        inpt, before, after = apply_pass(f.absolute(), action, bb_ind, start, start + self.window_size)
        if (not os.path.exists(self.store_path)):
            with open(self.store_path, 'w') as f:
                f.write(f'{inpt};{before};{after};;')
        else:
            with open(self.store_path, 'a') as f:
                f.write(f'{inpt};{before};{after};;')
    
    def act_over_all(self):
        bbInd = 0
        start = 0
        for _, _, file in os.walk(self.dir_prefix):
            for f in file:
                inProg = True
                while inProg:
                    for ac in self.actions:
                        try:
                            self.act(ac, (self.dir_prefix / f).absolute(), bbInd, start)
                            start += 1
                        except OutOfBlockException:
                            bbInd += 1
                            start = 0
                        except OutOfProgramException:
                            inProg = False
                            break
        os.system('rm *.ll')


if (__name__ == '__main__'):
    driver = OptDriver(['mul2shl','andmask2trunc','add0','xor_self_zero'], 'tmp.csv', '../ll', window_size = 2)
    driver.act_over_all()
