# NASA Predictive Maintenance: Remaining Useful Life (RUL) Prediction

Neural Networks course project (AIE231), Alamein International University.  
Predicting how many operating cycles a turbofan engine has left before it fails, from its sensor readings.

---

## 1. Problem statement

**User:** a maintenance planner who schedules engine servicing.  
**Prediction:** given the last 30 cycles of sensor readings of an engine, predict its **Remaining Useful Life (RUL)**, the number of operating cycles left before failure (a regression task).

**Cost of a wrong prediction:** an error in either direction is costly. Predicting too *little* life triggers an early, unnecessary maintenance and wastes engine life. Predicting too *much* life (a *late* prediction) is worse, because the engine may fail before it is serviced.

## 2. Dataset

| Item | Description |
|---|---|
| Name | NASA C-MAPSS turbofan engine degradation simulation, subset **FD001** |
| Content | Run-to-failure sensor data of simulated engines: 1 operating condition, 1 fault mode (HPC degradation) |
| Files | `PM_train.csv` (20,631 rows, 100 engines), `PM_test.csv` (13,096 rows, 100 engines), `PM_truth.csv` (true RUL of the 100 test engines) |
| Columns | Engine `id`, `cycle`, 3 operational settings, 21 sensors |
| Source | [NASA Prognostics Center of Excellence Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository) |
| Data quality | No missing values and no duplicate rows. The sensor readings are noisy, and 7 of the 24 settings/sensors are constant. |

The raw data is **not stored in this repository**. See [How to run](#6-how-to-run).

## 3. Task definition and metrics

- **Input:** a window of 30 consecutive cycles × 18 features, shape `(30, 18)`.
- **Output:** one number, the predicted RUL in cycles.
- **Loss:** mean squared error (MSE) for the Neural Networks.
- **Primary metric:** **RMSE** in cycles on the 100 test engines.
- **Secondary metrics:** MAE (cycles), R², and the **NASA asymmetric score**, which penalises late predictions more than early ones. Lower is better for RMSE, MAE and NASA score.
- **Test set:** the last 30 cycles of each test engine, with the true RUL from `PM_truth.csv`. It is used for final reporting; model choices are made using validation data.

## 4. Data preparation (leak-free)

Implemented in `src/data.py`, run from `notebooks/02_data_preprocessing.ipynb`.

1. **Target:** The consolidated notebook uses the uncapped target, `RUL = last cycle of the engine - current cycle`; the capped-at-125 variant was used in the earlier per-member notebooks.
2. **Split by engine:** 80 training engines / 20 validation engines (`GroupShuffleSplit`, seed 42). No engine appears in both sets.
3. **Constant features removed:** decided on training engines only. Removed features: `setting3, s1, s5, s10, s16, s18, s19`. This leaves 18 input features.
4. **Scaling:** `StandardScaler` fitted on training engines only, then applied to validation and test.
5. **Windows:** sliding windows of 30 cycles over each engine. For the test set, only the last window of each engine is used.
6. **Export:** there are two prepared-data files, and they are not interchangeable. `notebooks/prepared_data.npz` is written by notebook 02 and used only inside that notebook; its target is not capped. `artifacts/prepared_data.npz` is built by `src/data.py` (`prepare_dataset` then `save_dataset`) and is the file notebooks 03, 04 and 06 read; its target is capped at 125 cycles. Neither file is stored in git, and both are rebuilt from `data/`.
7. **Validation protocol:** validation data is kept separate from training. The test set is used for final evaluation, not model selection.

## 5. Results

### 5.1 Baseline and neural network comparison

Implemented in `src/models.py` and `src/evaluate.py`, and run from the project notebooks. The three baselines use the flattened input window (540 values). Hyperparameters are selected using validation data.

| Model | Test RMSE | Test MAE | Test R² | Test NASA score |
|---|---:|---:|---:|---:|
| Trivial (always predicts the mean training RUL, 94.75) | 45.791 | 36.616 | -0.214 | 73,243 |
| Ridge Regression (alpha = 1000) | 26.108 | 22.420 | 0.605 | **3,199.7** |
| Random Forest (100 trees) | 25.304 | 18.939 | 0.629 | 4,533.6 |
| Model A, SimpleRNN (6,369 parameters) | 26.987 | 19.622 | 0.578 | 8,427 |
| Model B, LSTM (34,209 parameters) | 26.205 | 18.851 | 0.602 | 7,240.3 |
| Model C, GRU (26,081 parameters) | **25.139** | **18.477** | **0.634** | 3,373.1 |

These are uncapped-target results (`RUL = last cycle minus current cycle`, scaled by the maximum training RUL of 332); an earlier run with the target capped at 125 cycles gave different values.

The GRU is the best model in this comparison on RMSE, MAE and R². Ridge has the best NASA score. Both RMSE and NASA score are reported because they measure different aspects of prediction error.

### 5.2 Experiments and optimization (Member 5)

Implemented in `notebooks/05_experiment_optimization.ipynb`. This stage compares recurrent architectures, tunes the training configuration, performs ablation studies, demonstrates a manual training step with `tf.GradientTape`, and evaluates the final configuration across three random seeds.

**Architecture comparison (validation selection set):** LSTM achieved an RMSE of 26.529, while GRU achieved 26.500. GRU was selected as the more parameter-efficient option (26,081 parameters compared with 34,209 for LSTM).

**Hyperparameter experiments:** the notebook tested learning rates (0.0003, 0.001, 0.003), batch sizes (128, 256, 512), four optimizers (SGD, SGD with momentum, RMSprop, Adam), optimizer-specific learning rates, and recurrent layer widths (32/16, 64/32, 128/64). RMSprop achieved the best optimizer-comparison validation selection RMSE (25.696). The selected combined configuration used a GRU with 2 recurrent layers (64/32 units), Dense(16), dropout 0.2, RMSprop, learning rate 0.001, gradient clipping (`clipnorm=1`), batch size 128, and a 30-cycle input window.

**Ablation studies:** removing dropout increased validation selection RMSE from 25.466 to 27.470; using one recurrent layer increased it to 26.538; and removing the cycle feature increased it to 25.926. Removing gradient clipping made almost no difference to this metric (25.466). Disabling Early Stopping increased validation selection RMSE to 31.766.

**Final three-seed results:** the final configuration was evaluated with seeds 42, 123 and 2026. The following results are reported as mean ± standard deviation:

| Metric | Validation mean | Validation std | Test mean | Test std |
|---|---:|---:|---:|---:|
| RMSE | 17.026 | 3.307 | 25.377 | 2.496 |
| MAE | 12.465 | 2.770 | 19.151 | 1.771 |
| R² | 0.889 | 0.043 | 0.625 | 0.072 |
| NASA score | 167.2 | 105.421 | 3598.326 | 1787.003 |

The deployment seed was selected using validation results only (seed 2026). These Member 5 results are reported separately from the Member 6 evaluation below; the reported evaluations should not be combined into one direct model ranking without confirming identical evaluation inputs and preprocessing.

### 5.3 Evaluation and deployment (Member 6)

Member 6 adds the final evaluation utilities, prediction interface, error-analysis outputs, and a demonstration application.

**Final deployment model:** GRU, Seed 2026.

**Evaluation results recorded by the Member 6 evaluation script:**

| Metric | Result |
|---|---:|
| MAE | 17.2633 |
| RMSE | 22.6454 |
| R² | 0.7030 |
| NASA Score | 1690.6788 |

These values are the results recorded for the Member 6 evaluation run. They are kept separate from the Member 5 three-seed summary because the evaluation runs and reported summaries are distinct.

**Member 6 deliverables:**

- `src/predict.py`: prediction helper for a preprocessed input sequence using the project model. Its paths are resolved from the file's location, so it works from any working directory.
- `src/evaluate_deployment.py`: Member 6's standalone evaluation: MAE, RMSE, R², and NASA score, saved to a CSV file.
- `src/evaluate.py`: the shared evaluation helpers (metrics, plots, worst-engine table) used by notebooks 03 and 04.
- `src/app.py`: Streamlit demonstration interface for uploading a preprocessed `.npy` sequence and displaying its predicted RUL.
- `Live Demo` :[Open Streamlit App] (https://nasa-predictive-maintenance-rul-clhucnr8ejmkjnxxc9zdv9.streamlit.app/)
- `requirements.txt`: lists the Python packages required by the project.
- `experiments/member6/`: stores Member 6 evaluation and analysis outputs. It is created when `notebooks/06_Evaluation_and_Deployment.ipynb` runs, so it is not in the repository until then.

**Input note for the demo:** the Streamlit interface expects one sequence that has already been preprocessed using the same feature order and scaling as the model input. It is not a raw CSV upload interface. The application should be run in an environment where Streamlit and the project's model dependencies are installed.

## 6. How to run

**Requirements:** use the Python version and package versions specified in `requirements.txt`. The notebooks can be run in Google Colab or Jupyter.

```bash
git clone https://github.com/yomna-0/nasa-predictive-maintenance-rul.git
cd nasa-predictive-maintenance-rul
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyterlab
```

1. **Get the data.** Run `python data/download_data.py`. It downloads the FD001 files and writes `PM_train.csv`, `PM_test.csv` and `PM_truth.csv` into `data/`.
2. **Prepare the data.** Run all cells of `notebooks/02_data_preprocessing.ipynb`.
3. **Run the baselines.** Run all cells of `notebooks/BaselineModels.ipynb`.
4. **Run the Neural Network notebooks.** Run `notebooks/03_model_a_simplernn.ipynb` and `notebooks/04_models_b_c_lstm_gru.ipynb`.
5. **Run Member 5 experiments.** Run `notebooks/05_experiment_optimization.ipynb` from top to bottom.
6. **Run Member 6 evaluation.** Run all cells of `notebooks/06_Evaluation_and_Deployment.ipynb`. It loads `artifacts/prepared_data.npz` and the final models in `models/member5/` itself, and rebuilds the prepared data if it is missing, so it runs from a fresh clone without running the other notebooks first. Member 6's evaluation functions are in `src/evaluate_deployment.py`.
7. **Run the demo.** In an environment with the dependencies installed, launch the Streamlit app from the repository root with:

```bash
streamlit run src/app.py
```


The dashboard opens with a list of four demo engines from `demo_inputs/`: one the model was trained on, two test engines it never saw, and one clear failure case. Picking one shows the predicted RUL, the true RUL and the error straight away. The model and the fitted scaler are both in the repository (`models/member5/final_model.keras` and `models/member5/preprocessing.joblib`), so starting the app trains nothing and fits nothing. The upload box under the list still accepts a raw `.csv` window or a prepared `.npy` / `.npz` sequence, and a file that carries no true RUL is reported as such instead of showing a number. The demo needs no data download and no notebook.

8. **Train from the command line (optional).** The notebooks above are the record of the training runs; the same loop is available as a script from the repository root:

```bash
python -m src.train --model gru
```

`--model` takes `simplernn`, `lstm`, `gru` or `all`, and `--seed` and `--max-epochs` override `configs/default.json`. It writes the model to `models/model_<arch>.keras`, the parameter counts to `experiments/runs/param_counts_<arch>.csv`, and appends a row to `experiments/experiment_log.csv`.

Steps 1, 2 and 7 above were timed on a fresh copy of the repository (one CPU, warm pip cache; a laptop or a Colab session will differ):

| Step | Time |
|---|---:|
| copy of the repository (no `data/`, no `artifacts/`) | 0 s |
| `python -m venv .venv` | 2 s |
| `pip install -r requirements.txt` | 47 s |
| `python data/download_data.py` | 1 s |
| `streamlit run src/app.py`, until the engine list is usable | 10 s |
| picking an engine, until the prediction and the true RUL appear | 1 s |

## 7. Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── evaluate_deployment.py
│   ├── predict.py
│   └── app.py
├── configs/
│   └── default.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── BaselineModels.ipynb
│   ├── 03_model_a_simplernn.ipynb
│   ├── 04_models_b_c_lstm_gru.ipynb
│   ├── 05_experiment_optimization.ipynb
│   └── 06_Evaluation_and_Deployment.ipynb
├── experiments/
│   ├── baseline_results.csv
│   └── experiment_log.csv
├── models/
│   └── member5/
│       ├── best_configuration.json
│       ├── final_model.keras
│       ├── final_gru_seed_{42,123,2026}.keras
│       └── preprocessing.joblib
├── demo_inputs/
│   ├── README.md
│   ├── catalog.csv
│   ├── engine_{009,021,088}.csv
│   ├── engine_train_003.csv
│   └── make_demo_inputs.py
├── report/
└── data/
    └── download_data.py
```

`artifacts/prepared_data.npz`, `experiments/member6/`, `experiments/runs/`, `evaluation_results/` and the trained baseline and Model A/B/C files are produced when the notebooks run, so they are not part of the repository. The files that are in the repository are the ones listed above.

## 8. Project status

| Milestone | Status |
|---|---|
| 1. Topic settled (problem, dataset, metric, roles) | Done |
| 2. Baselines ready (EDA, leak-free preprocessing, two baselines) | Done |
| 3. Neural Networks (3 architectures, initial curves) | Done |
| 4. Tuning, ablations, three-seed final results | Done |
| 5. Evaluation and deployment utilities (Member 6) | Done: the notebook runs from a fresh clone and the demo loads the saved model |
| Final integration: repository, report, and slides | Done |

## 9. Team

| Member | Name | GitHub | Work package |
|---|---|---|---|
| 1 | *Rahma Ahmed* | *@ra3944944-crypto* | Data preprocessing |
| 2 | *Yomna Ayman* | *@yomna-0* | Baseline models |
| 3 | *Salma Waleed* | *@SalmaWaleed-28* | Neural Network model 1 |
| 4 | *Malak Mahmoud* | *@malakmahmoud0006-cell* | Neural Network models 2 and 3 |
| 5 | *Heba Mohammed* | *@heba-mansour6* | Experiments and optimization |
| 6 | *Noor Refaat* | *@NoorRefaat2006* | Evaluation and deployment |

## 10. References

1. A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
2. A. Saxena, K. Goebel, D. Simon and K. Eklund (2008). "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO.
