# TriHEPAR

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25122530.svg)](https://doi.org/10.5281/zenodo.25122530)

**Three-class HEPatocellular-carcinoma Additive Risk**: interpretable prediction of
hepatocellular carcinoma under competing risks in cirrhosis.

Short-term prediction of hepatocellular carcinoma (HCC) in adults with cirrhosis
from the Andalusian Population Health Database (BPS), standardised to the
OMOP Common Data Model. TriHEPAR, an Explainable Boosting Machine (EBM), predicts,
from one year of routine records, whether the next 12 months bring HCC, death or liver
transplantation without HCC, or neither. It is compared with aMAP and the
Toronto HCC Risk Index (THRI) under competing risks, and recalibrated to an
absolute risk of HCC.

Patient-level data never leave the secure environment where the pipeline runs;
only aggregates (counts of at least 10, curves, metrics) are exported.

## Setup

Install [pixi](https://pixi.sh), then:

```bash
cp assets/example.env .env   # fill in the cache and data-server paths
make                         # environments, DVC cache, git hooks, tests
```

Two environments: `default` holds what the pipeline needs; `dev` adds tests,
linting, Quarto and Jupyter (`pixi run -e dev ...`).

## Pipeline

Every stage is a script run by [DVC](https://dvc.org) with the parameters of
`params.yaml` (risk categories in `params_segmentation.yaml`). Run all of it
with `pixi run dvc repro`.

<!-- stages:start -->

```mermaid
flowchart TD
  retrieve_raw_data --> initial_clean
  initial_clean --> set_population
  set_population --> set_history
  set_history --> featurize
  featurize --> train
  set_history --> train
  featurize --> train_binary
  set_history --> train_binary
  train --> validate
  validate --> evaluate
  initial_clean --> gen_scores_data
  featurize --> run_score_comparison
  gen_scores_data --> run_score_comparison
  initial_clean --> run_score_comparison
  train --> run_score_comparison
  train_binary --> run_score_comparison
  train_final --> run_score_comparison
  run_score_comparison --> plot_score_comparison
  featurize --> train_final
  gen_scores_data --> train_final
  initial_clean --> train_final
  train --> train_final
  validate --> train_final
  featurize --> calibration_sensitivity
  gen_scores_data --> calibration_sensitivity
  initial_clean --> calibration_sensitivity
  train --> calibration_sensitivity
  train_final --> calibration_sensitivity
  featurize --> province_validation
  initial_clean --> province_validation
  run_score_comparison --> province_validation
  train --> province_validation
  run_score_comparison --> decision_curve
  train_final --> decision_curve
  run_score_comparison --> crf_comparison
  train --> crf_comparison
  initial_clean --> flow_counts
  retrieve_raw_data --> flow_counts
  set_population --> flow_counts
  featurize --> table1
  initial_clean --> table1
  set_history --> table1
  retrieve_raw_data --> extract_glassbox
  train --> extract_glassbox
  train_binary --> extract_glassbox
  train_final --> extract_glassbox
```

| Stage | Script | Writes |
|---|---|---|
| retrieve_raw_data | `src/retrieve_raw_data.py` | `data/raw` |
| initial_clean | `src/initial_clean.py` | `data/clean` |
| set_population | `src/set_population.py` | `data/population` |
| set_history | `src/set_history.py` | `data/history` |
| featurize | `src/featurize.py` | `data/features` |
| train | `src/train.py` | `data/train` |
| train_binary | `src/train.py` | `data/train_binary` |
| validate | `src/validate.py` | `data/validate` |
| evaluate | `src/evaluate.py` | `data/evaluate` |
| gen_scores_data | `src/gen_scores_data.py` | `data/scores_raw` |
| run_score_comparison | `src/run_score_comparison.py` | `data/score_comparison` |
| plot_score_comparison | `scripts/Analysis/Plot_score_comparison.py` | `data/score_comparison_paper` |
| train_final | `src/train_final.py` | `data/final_model` |
| calibration_sensitivity | `src/calibration_sensitivity.py` | `data/calibration_sensitivity` |
| province_validation | `src/province_validation.py` | `data/province_validation` |
| decision_curve | `src/decision_curve.py` | `data/decision_curve` |
| crf_comparison | `src/crf_comparison.py` | `data/crf_comparison` |
| flow_counts | `scripts/Analysis/Flow_counts.py` | `data/analysis/paper/Figure1_flow_counts.csv` |
| table1 | `scripts/Analysis/Generate_description_table.py` | `data/analysis/paper/Table_R1.xlsx`, `data/analysis/paper/Table_R1_diagnoses.csv`, `data/analysis/paper/Table_R1_missing.csv` |
| extract_glassbox | `scripts/Analysis/Extract_glassbox.py` | `data/analysis/paper/glassbox` |

<!-- stages:end -->

`make readme` rewrites the block above from `dvc.yaml`; `make test` fails while
it is out of date.

## Reproducing the paper

1. `pixi run dvc repro`: cohort, cross-validated models, the comparison with the
   scores, the deployment model, the sensitivity analyses (recalibration by sex
   and at time zeros without a lab visit; leave-one-province-out validation;
   decision curves; a competing-risks random forest as black-box comparator),
   Table 1, the flow counts and the glass-box aggregates.
2. `bash exprun_helper_scripts/exprun_model_variants.sh`: the binary,
   pair-interaction and full-record variants as DVC experiments, then
   `pixi run python scripts/Analysis/Compare_models.py` for their comparison.
3. Bring the aggregates out of the secure environment into `remote_results/`
   (`score_comparison/`, the CSVs of `final_model/`, `calibration_sensitivity/`,
   `province_validation/`, `decision_curve/`, `crf_comparison/`, `paper/` from
   `data/analysis/paper/`, `glassbox/`) and draw the figures locally with
   `scripts/Analysis/Plot_paper_{design,glassbox,deploy}.py`,
   `Plot_score_comparison.py --input remote_results/score_comparison
   --decision-curve remote_results/decision_curve` (net benefit is in its main
   figure) and `Plot_decision_curve.py --input remote_results/decision_curve`;
   each script's `--help` lists its inputs.

## Using the model

The released model is `deploy/hcc_ebm_model.json.gz`, the file `train_final`
writes to `data/final_model/`. It holds the preprocessing statistics, the bin
cut points and scores of the 104 shape functions, the intercepts and the
recalibration, and no patient-level data. `deploy/hcc_ebm.py` scores it with
numpy alone:

```python
import hcc_ebm
model = hcc_ebm.load("hcc_ebm_model.json.gz")
proba = hcc_ebm.predict_proba(model, features)  # event-free, HCC, death or transplant
risk = hcc_ebm.hcc_risk(model, proba, 12, years_since_diagnosis)  # HCC by 12 months
parts = hcc_ebm.contributions(model, features)  # each feature's share
```

`years_since_diagnosis` runs from the cirrhosis diagnosis to the prediction
date, and the horizon is 6, 12, 24 or 36 months. The module docstring gives the
input conventions. Another health system should
refit the recalibration (at least its baseline risk) before use.

## Layout

| Path | What |
|---|---|
| `src/` | pipeline stages (`src/<stage>.py`) and their helpers |
| `scripts/Analysis/` | paper tables, aggregates and figures |
| `deploy/hcc_ebm.py` | dependency-free scorer of the exported model |
| `exprun_helper_scripts/` | model variants as DVC experiments |
| `tests/` | unit and small integration tests (`make test`) |

## Development

`make format` (ruff), `make test` (pytest). The pre-commit hooks refuse large
files, private keys and patient identifiers, and a git filter strips notebook
outputs, which may hold patient data.


## License and citation

MIT; see [LICENSE](LICENSE). To cite the code, use the metadata in
[CITATION.cff](CITATION.cff) (GitHub's "Cite this repository").
Every release is archived on Zenodo: [10.5281/zenodo.25122530](https://doi.org/10.5281/zenodo.25122530)
resolves to the latest version, and v1.0.0 is
[10.5281/zenodo.25122531](https://doi.org/10.5281/zenodo.25122531).

## Personnel

### Contributors

Isidoro Gutiérrez-Álvarez [![ORCID](https://img.shields.io/badge/orcid-0000--0002--9078--3007-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-9078-3007)

Victor Manuel de la Oliva Roque [![ORCID](https://img.shields.io/badge/orcid-0000--0002--1444--3465-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-1444-3465)

Alberto Esteban-Medina [![ORCID](https://img.shields.io/badge/orcid-0000--0003--2265--0410-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0003-2265-0410)

### Scientific Management

Carlos Loucera [![ORCID](https://img.shields.io/badge/orcid-0000--0001--9598--6965-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0001-9598-6965)

### Management

Joaquin Dopazo [![ORCID](https://img.shields.io/badge/orcid-0000--0003--3318--120X-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0003-3318-120X)

### Clinical Management

Manuel Romero-Gómez [![ORCID](https://img.shields.io/badge/orcid-0000--0001--8494--8947-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0001-8494-8947)

Ángela Rojas [![ORCID](https://img.shields.io/badge/orcid-0000--0003--0853--4800-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0003-0853-4800)

Luis Calzadilla-Bertot [![ORCID](https://img.shields.io/badge/orcid-0000--0001--9221--0272-A6CE39?style=for-the-badge&logo=orcid&logoColor=white)](https://orcid.org/0000-0001-9221-0272)

