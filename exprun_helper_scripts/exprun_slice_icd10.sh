#!/bin/bash

# --> run pipeline changing n_char param from icd10_codes
dvc exp run -S "featurize_params.apply_func.3.count_sliced_icd10_codes.n_char=1"
dvc exp run -S "featurize_params.apply_func.3.count_sliced_icd10_codes.n_char=2"
dvc exp run -S "featurize_params.apply_func.3.count_sliced_icd10_codes.n_char=3"
