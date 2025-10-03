#!/bin/bash

# --> Check chronic bps 3 char with general conditions 1 and 3 char
dvc exp run --temp -S "featurize_params.apply_func.2.count_sliced_icd10_source_codes.n_char=3" -S "featurize_params.apply_func.3.count_sliced_icd10_source_codes.n_char=1"
dvc exp run --temp -S "featurize_params.apply_func.2.count_sliced_icd10_source_codes.n_char=3" -S "featurize_params.apply_func.3.count_sliced_icd10_source_codes.n_char=3"
# --> Check chronic bps 2 char with general conditions 1, 2 and 3 char
dvc exp run --temp -S "featurize_params.apply_func.2.count_sliced_icd10_source_codes.n_char=2" -S "featurize_params.apply_func.3.count_sliced_icd10_source_codes.n_char=1"
dvc exp run --temp -S "featurize_params.apply_func.2.count_sliced_icd10_source_codes.n_char=2" -S "featurize_params.apply_func.3.count_sliced_icd10_source_codes.n_char=2"
dvc exp run --temp -S "featurize_params.apply_func.2.count_sliced_icd10_source_codes.n_char=2" -S "featurize_params.apply_func.3.count_sliced_icd10_source_codes.n_char=3"
# --> Check chronic bps 1 char with general conditions 3 char
dvc exp run --temp -S "featurize_params.apply_func.2.count_sliced_icd10_source_codes.n_char=1" -S "featurize_params.apply_func.3.count_sliced_icd10_source_codes.n_char=3"
