# Repository Setup

This repository employs machine learning to predict Hepatocellular carcinoma (hcc) occurrence.

The repository comes with a *pyproject.toml* and *pixi.lock* file that manage the environment. Make sure you have pixi installed (just run `curl -fsSL https://pixi.sh/install.sh | bash`). See [pixi](https://pixi.sh/latest/).

## First steps

First of all we have to set the environment variables. To do this we have to create an `.env` file with the following variables:

```yaml
# -- LOCAL --
# Local shared cache in the same machine
DVC_CACHE_DIR="/path/to/dvc_remote"

# -- REMOTE --
# User a remote machine name (IP or via .ssh/config) to connect to
REMOTE_USER="user"
REMOTE_HOST="host"
# Remote data root path
REMOTE_DATA_DIR="/path/to/remote/data/"
```

If you have to use a proxy you can also add:

```yaml
# -- OTHER --
HTTPS_PROXY = "http://your.proxy.server:port"
HTTP_PROXY = "http://your.proxy.server:port"
```

## Configuring and installing

To configure the environment, first run the makefile typing:

```bash
make
```

To activate the environment in the shell use:

```bash
pixi shell
```

This is equivalent to run `conda activate .venv`. To exit the environment just type `exit`.

To run a comand without entering the environment you can do `pixi run <insert-your-commands-here>`.

## Pipeline stages

The pipeline can be summarized in the following diagram:

```mermaid
flowchart TD
        node1["retrieve_raw_data<br><i>data/raw/</i>"]
        node7["initial_clean<br><i>data/clean/</i>"]
        node2["set_population<br><i>data/population/</i>"]
        node3["set_history<br><i>data/history/</i>"]
        node4["featurize<br><i>data/features/</i>"]
        node5["train<br><i>data/train/</i>"]
        node6["predict<br><i>data/predict/</i>"]

        node1-->node7
        node7-->node2
        node2-->node3
        node3-->node4
        node4-->node5
        node5-->node6
        node3-->node5
```

At each step, the top text defines the stage name and the bottom text, in italics, defines the directory where data generated at the stage will be saved.
I.e., data generated for each stage name will be saved in the corresponding folder, e.g. **set_history** in *data/history/* and **train** in *data/train/*,

To run the pipeline just run the following command:

```bash
dvc repro 
```

See [DVC pipelines](https://dvc.org/doc/user-guide/pipelines) for more details.

The pipeline assumes the following:

- You have access to a shared location in the local machine to [share the dvc cache](https://dvc.org/doc/user-guide/how-to/share-a-dvc-cache#configure-the-shared-cache).
- You need to retrieve data from a remote location that you can access through ssh.
- Data is structured following the [OMOP-CDM v5.4](https://ohdsi.github.io/CommonDataModel/cdm54.html) standard.
- All data is going to be stored as .parquet files.

### Retrieving the data

The first stage, `retrieve_raw_data`, will retrieve the raw data from the remote machine. Files will be transfered into the shared cache and place in your repository as symlinks.

Data retrieval and placement are configured by the parameters `repo_data_folder` and `remote_raw_data_folders`, under the general_params section in `params.yaml`. 

The stage follows two simple steps:

1. Files will be retrieved from the directories defined with parameter `remote_raw_data_folders` at the remote location `${REMOTE_USER}@${REMOTE_USER}:${REMOTE_DATA_DIR}`.
2. All files and folders within the directory at `remote_raw_data_folders` will be placed under `${repo_data_folder}/raw/`.

No transformations are done to the original files at this stage.

Note: There is a temporary `retrieve_raw_bps_data` stage that brings original bps data. This will be removed in the future.

### Initial clean

Raw data might have records we want to remove before any further processing. This can be done at the initial_clean stage.

This stage is is not mandatory and is only present as an optional convenience tool. If not needed, just leave the parameter section empty:

```yaml
# -- initial_clean params --
initial_clean_params:

# -- set_population params --
set_population_params:
...
```

It is important to note that the goal of this stage is to permanently remove records or patients, i.e. remove patients that do not fit the study criteria or fix data issues before starting the actual pipeline. If detailed parametrization is needed, it would be better to adress it at the featurization stage later on.

Due to this and the heterogenity of different projects, this stage parametrization is limited. Current implementation is based on creating a function that provides, in this order:

- a list of values, eg, [1234,1314,1512]
- the column name where those values need to be removed from, eg. "person_id",
- a short string to print during processing to clarify why the records are being removed.

As an example:

```python
  # -- Retrieve codes to remove -------------------------------------
  # Initialize the codes_to_remove
  codes_to_remove = []

  # -- Add here more if clauses to add cleaning functions
  if clean_params.get("remove_hcc_without_cirrhosis", False):
      print(" - Will remove patients with hcc but without cirrhosis")
      codes_to_remove.append(get_patients_with_hcc_without_cirrhosis())
```

Function `get_patients_with_hcc_without_cirrhosis()` will return a tuple with a list of patients, the string `person_id` and the message, "hcc without cirrhosis".

To use this function the string `remove_hcc_without_cirrhosis` has to be added to `params.yaml`: 

```yaml
# -- initial_clean params --
initial_clean_params:
  remove_hcc_without_cirrhosis: True
```

Any additional function will have to be added before the `main()` function in `src/initial_clean.py`.
Then an if clause has to be added under the header ```# -- Retrieve codes to remove --``` as above.

These requirements, albeit somewhat cumbersome, allows to deactivate the behavior and also track with DVC which transformations were done to the data.

If parameter `initial_clean_params` is empty, no changes will be done to the data.

### Retrieve initial population

The second stage, `set_population`, performs the population selection schema used in:

```markdown
Yeh MCH, Wang YH, Yang HC, Bai KJ, Wang HH, Li YCJ
Artificial Intelligence–Based Prediction of Lung Cancer Risk Using Nonimaging Electronic Medical Records: Deep Learning Approach
J Med Internet Res 2021;23(8):e26256
https://doi.org/10.2196/26256
```

This stage does the following:

1. Restricts the data to records occurring after the begining of a defined `start_year` and before the end of defined `end_year`.
   - These parameters are defined in section `set_population_params` at `params.yaml`
2. Keep records that are considered clinical history of the patients.
   - These records can be preserved using the parameter `static_type_concept_ids` in `set_population_params`.
   - Any type_concept_id within the list will be preserved if it occurs before `start_year`.
     - Usually omop code 32840 - EHR Problem list, is reserved for this task.
   - Every record after `end_year` will be removed, regardless of type_concept_id.
3. Generates the outcome to train the model.
   - Related parameters are defined in section `set_population_params` at `params.yaml`.
   - Details are provided in the next section.

An example of parameters for the first two parts of this stage would be:

```yaml
# -- set_population params --
set_population_params:
  start_year: 2017
  end_year: 2023
  static_type_concept_ids:
    - 32840
```

### Outcome generation

Outcomes are stored in a table, `outcome.parquet`, with columns:

- `person_id`: The id of the patient
- `index_date`: The date of the main diagnosis that we want to predict
  - For patients with the diagnosis this date will be the actual diagnosis date.
  - For patients without the diagnosis this date will be assigned at random.
- `outcome`: Bool indicating if the patient has the main diagnosis (1) or not (0).

The outcome generation process first generates the positive outcomes (1) and then the negative outcomes (0).

Currently, the positive outcome generation is done by the function `genby_record_presence` at `src.cohort_generation.cases` module. This function assigns outcome 1 to patients that have records of certain condition/procedure/drug/measurement/other in a specific OMOP table. The earliest record date will be assigned as the `index_date`.

If there are no such records, **patients are considered controls and outcome 0 will be assigned**.

To assign the `index_date` for control patients two options are provided:

- 'random': a random `index_date` will be selected from visits in the VISIT_OCCURRENCE table.
- 'fixed_date': a fixed date will be assigned to every control. Two possible methods exist:
  - 'last': assigns the last day of the `end_year` parameter at `set_population_params`.
  - A fixed date with format "%Y-%m-%d". Assigns all patients that date as index_date.

These options are coded at the module `src.cohort_generation.controls`. 

Outcome generation is defined by the sections `positive_outcome_params` and `negative_outcome_params` at `params.yaml`.

As an example:

```yaml
# -- Outcome generation params --
outcome_generation_params:
  positive_outcome_params:
    target_table: CONDITION_OCCURRENCE # Name of the OMOP table to check
    target_column: condition_concept_id # Name of the column to check
    target_concept_ids: # each code that will be assigned as case
      - 198964 
      - 197494 
      - 439672 
  negative_outcome_params: 
    method: random
    date_seed: 42
```

The above example will set outcome 1 for any patient that:

- At table `target_table` [CONDITION_OCCURRENCE]
  - At column `target_column` [condition_concept_id]
    - Has any concept_id code within the list `target_concept_ids` [198964, 197494, 439672]

Any remaining patient will be assigned a random `index_date` picked from records at table `VISIT_OCCURRENCE`. The seed for this random choice can be set with param `date_seed` at `set_population_params` section at `params.yaml`.

Another example. If the `negative_outcome_params` were:

```yaml
  negative_outcome_params: 
    method: fixed_date
    fixed_date: 'last'
```

Any remaining patient will be assigned the date `2023-12-31`, since `end_year` param in `set_population_params` is 2023. An equivalent approach would be to write directly:

```yaml
  negative_outcome_params: 
    method: fixed_date
    fixed_date: '2023-12-31'
```

### Define history time window

Before featurizing and training, a history time window will be used to select what records will be used for training. The idea behind this approach is to restrict the information provided to the model. This allows to perform a validation in the future with the remaining data.

The parameters, `history` and `horizon`, used to define the time window, can then be used as hyperparameters of the model.

Visually the idea is the following:

```markdown
Past       history            horizon   index_date        Future
  ◄───────────│✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓│──────────│────────────────>
              └─ History window ─┘
```

The `history` and `horizon` parameters are defined as number of days before the index_date. They are set in the `set_history` section at `params.yaml`. These parameters are essentially hyperparameters of the model.

As an example:

```yaml
# -- set_history params --
set_history_params:
  horizon: 30
  history: 180
```

This will restrict training data to records that happened **strictly** between 210 days (`history+horizon`) before the `index_date` and 30 days (`horizon`) before the `index_date`.

Please note that any clinical history records defined with `static_type_concept_ids` at section `set_population_params` will be preserved as well.

### Featurizing

The next stage, `featurize`, generates the features that will be used to train the model. The parameter `apply_func`, under the section featurize_params in `params.yaml` defines the list of functions that will be applied to generate the features.

As an example:

```yaml
featurize_params:
  apply_func:
    - count_event:
        omop_table: condition_occurrence
        col_to_count: condition_concept_id
        output_name: condition_count
    - count_event:
        omop_table: measurement
        col_to_count: measurement_concept_id
        output_name: measurement_count
```

With the above setup the following steps will be followed **in order**:

1. The function `count_event` will be applied first with the parameters:
   - `omop_table = condition_occurrence`
   - `col_to_count = condition_concept_id`
   - `output_name = condition_count`
2. The function `count_event` will be applied first with the parameters
   - `omop_table = measurement`
   - `col_to_count = measurement_concept_id`
   - `output_name = measurement_count`

For a function to be used it just needs to be registered within the file `src/featurization/featurization.py`. As an example:

```python
from featurization.count import count_event

featurizers = {
    "count_event": count_event,
}
```

The feature generation function just needs to be defined in a python script, imported, and added to the `featurizers` dictionary.

Please note:

- The `featurize.py` script will run the function with the provided parameters (if any), take the returned pandas DataFrame and save it.
- The function needs to return a pandas dataframe with one row per `person_id`.
- The function itself does not need to have any parameters.
- The parameter `output_name` is mandatory, but it will not be passed to the function.
  - The parameter `output_name` will be used to save the generated features as `${output_name}.parquet` at the folder `data/features/`.
  - The parameter `output_name` will be used at the train stage to select features to train the model.
- To load a specific omop table, you can use the helper function `read_history_table`, defined in `src/utils/files.py`.

### Train

The next stage, `train`, will train the model. The section train_params in params.yaml defines what happens in this stage. As an example:

```yaml
train_params:
  preprocessors_to_use: 
    measurement_count: num
  n_repeats: 1
  n_splits: 2
  model:
    name: lrcv
    params:
      max_iter: 1000
      scoring: matthews_score
      class_weight: balanced
```

#### Preprocessing data

`preprocessors_to_use` is a dict that defines what preprocessing will be applied to each feature file generated in the `featurize` stage. In the example, the preprocessor `num` will be applied on the feature file `measurement_count`.

For a preprocessor to be used it just needs to be registered within the file `src/preprocessors/preprocessors.py`. As an example:

```python
# src/preprocessors/preprocessors.py
from preprocessors.num import num

preprocessors = {
    "num": num,
}
```

```python
# src/preprocessors/num.py
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

num = Pipeline(
    steps=[
        (
            "scaler", 
            StandardScaler()),
        (
            "nan_0",
            SimpleImputer(missing_values=np.nan, strategy="constant", 
            fill_value=0),
        ),
    ]
)
```

The preprocessors just needs to be defined in a python script, imported, and added to the `preprocessors` dictionary.

Please note:

- The preprocessor has to be a scikit Pipeline object.
- The preprocessor will be applied to all columns in the feature file.
  - To apply different preprocessors, simply generate the data in different files using different featurizers.

#### Split strategy

Data splitting is done with a [`RepeatedStratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RepeatedStratifiedKFold.html). The splitting is modulated in the `params.yaml` file via the params:

- `random_state`, at general_params sections, which controls the random seed.
- `n_repeats`, at train_params sections, which controls the number of repeats.
- `n_splits`, at train_params sections, which controls the number of splits.

#### Model selection

Finally, to apply a model to the generated features, the model and its parameters are defined by the `model` params at the train_params section of the file `params.yaml`. As an example:

```yaml
model:
  # -- Logistic Regression CV
  name: lrcv
  params:
    max_iter: 1000
    scoring: matthews_score
    class_weight: balanced
```

In this example, a logistic regression model will be fit using the params:

- `max_iter = 1000`
- `scoring = matthews_score`
- `class_weight = balanced`

For a model to be used it just needs to be registered within the file `src/models/models.py`. As an example:

```python
# src/models/models.py
from sklearn.linear_model import LogisticRegressionCV

from models.NumericEBM import NumericEBM

models = {"lrcv": LogisticRegressionCV, "ebm": NumericEBM}
```

```python
# src/models/NumericEBM.py
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier


# The EBM returns predictions as <U32 dtype, which messes with scoring and
# prints. We are going to make a wrapper to fix that
class NumericEBM(ExplainableBoostingClassifier):
    def predict(self, X):
        # Get original predictions
        preds = super().predict(X)
        # Convert to numeric
        return np.array(preds).astype(float)

    def predict_proba(self, X):
        # Get original probabilities
        probs = super().predict_proba(X)
        # Ensure numeric
        return np.array(probs).astype(float)
```

Please note:

- The model has to be a scikit model estimator or compatible with the scikit-learn environment.

#### Predict

The final stage, `predict`, uses the model previously trained to predict the outcome for the whole dataset without splits.
