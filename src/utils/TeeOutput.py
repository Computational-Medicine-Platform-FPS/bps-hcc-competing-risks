"""
Print to the terminal and to a stage's output.log at once, so every DVC stage
keeps a record of what it did.
"""

import sys


def print_params(pname: str, pvalue: dict | str, _n_space=1):
    """Print a parameter, nested dicts indented one space per level."""
    if isinstance(pvalue, dict):
        print(f"{' ' * _n_space}{pname}:", flush=True)
        _n_space += 1
        for pname_inner, pvalue_inner in pvalue.items():
            print_params(pname_inner, pvalue_inner, _n_space)
    else:
        print(f"{' ' * _n_space}{pname}: {pvalue}", flush=True)


class TeeOutput:
    """A stdout stand-in that writes to the terminal and to file_path."""

    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.file = open(file_path, "w")

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
        # Flush every write, so the log is complete even if the stage crashes
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def close(self):
        self.file.close()
