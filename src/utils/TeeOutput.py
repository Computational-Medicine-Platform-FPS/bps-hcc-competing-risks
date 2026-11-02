"""
This class helps to save prints during script execution to a log file
for future reference
"""

import sys


def print_params(pname: str, pvalue: dict | str, _n_space=1):
    """Prints a parameter and its value in one or several lines
    depending on its contents.

    Parameters
    ----------
    pname : str
        parameter name
    pvalue : dict | Str
        value assigned to the paramters
    _n_space : int
        Internal param to control the indentation
    """
    # If it is a dict, rerun the function
    if isinstance(pvalue, dict):
        print(f"{' ' * _n_space}{pname}:", flush=True)
        _n_space += 1
        for pname_inner, pvalue_inner in pvalue.items():
            print_params(pname_inner, pvalue_inner, _n_space)
    else:
        print(f"{' ' * _n_space}{pname}: {pvalue}", flush=True)


class TeeOutput:
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.file = open(file_path, "w")

    def write(self, message):
        self.terminal.write(message)
        self.file.write(message)
        self.file.flush()  # Ensure immediate writing to file

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def close(self):
        self.file.close()
