# NASA Predictive Maintenance: Remaining Useful Life (RUL) Prediction

Neural Networks course project (AIE231), Alamein International University.  
Predicting how many operating cycles a turbofan engine has left before it fails, from its sensor readings.

Full write-up: [`report/Project_Report.pdf`](report/Project_Report.pdf) (10 pages), slides in `report/NASA_RUL_Presentation.pdf`. The results in Section 5 are that report's numbers, and they are outputs of `project-neural.ipynb`.

---

## 1. Problem statement

**User:** a maintenance planner who schedules engine servicing.  
**Prediction:** given the last 30 cycles of sensor readings of an engine, predict its **Remaining Useful Life (RUL)**, the number of operating cycles left before failure (a regression task).

**Cost of a wrong prediction:** an error in either direction is costly. Predicting too *little* life triggers an early, unnecessary maintenance and wastes engine life. Predicting too *much* life (a *late* prediction) is worse, because the engine may fail before it is serviced. The asymmetric NASA score used below encodes that difference: a late prediction of a given size costs roughly three times a cautious one.

## 2. Dataset

| Item | Description |
|---|---|
| Name | NASA C-MAPSS turbofan engine degradation simulation, subset **FD001** |
| Content | Run-to-failure sensor data of simulated engines: 1 operating condition, 1 fault mode (HPC degradation) |
| Files | `PM_train.csv` (20,631 rows, 26 columns, 100 engines), `PM_test.csv` (13,096 rows, 100 engines), `PM_truth.csv` (100 rows, true RUL of the 100 test engines) |
| Columns | Engine `id`, `cycle`, 3 operational settings, 21 sensors |
| Target | Training labels run from 0 to 332 cycles (mean 94.75); test labels run from 7 to 145 (mean 75.52, median 86, standard deviation 41.765). The training set therefore spends most of its rows where the test set never goes. |
| Source | [NASA Prognostics Center of Excellence Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository) |
| Data quality | No missing values, no duplicate rows, no categorical column. The sensor readings are noisy, and 7 of the 25 candidate features hold a single value across all 20,631 training rows. |

The raw data is **not stored in this repository**. See [How to run](#6-how-to-run).

## 3. Task definition and metrics

- **Input:** a window of 30 consecutive cycles × 18 features, shape `(30, 18)`. The 18 channels are the cycle index, two operational settings and fifteen sensors.
- **Output:** one number, the predicted RUL in cycles.
- **Target:** the uncapped RUL, `RUL = last cycle of the engine - current cycle`. It is divided by `RUL_SCALE = 332.0` (the largest training label) for training and multiplied back for reporting, so every metric below is in cycles.
- **Loss:** mean squared error (MSE) for the Neural Networks.
- **Primary metric:** **RMSE** in cycles on the 100 test engines.
- **Secondary metrics:** MAE (cycles), R², and the **NASA asymmetric score**, which penalises late predictions more than early ones. Lower is better for RMSE, MAE and NASA score.
- **Test set:** the last 30 cycles of each test engine, with the true RUL from `PM_truth.csv`. It is used once, for final reporting; model choices are made using validation data.

## 4. Data preparation (leak-free)

Implemented in `src/data.py`, run from `notebooks/02_data_preprocessing.ipynb` and, in the consolidated notebook, from Parts 1 to 8.

1. **Target:** the consolidated notebook uses the uncapped target, `RUL = last cycle of the engine - current cycle`, with no clipping anywhere in its pipeline. The capped-at-125 variant was used in the earlier per-member notebooks.
2. **Split by engine:** 80 training engines / 20 validation engines (`GroupShuffleSplit`, seed 42). No engine appears in both sets. This gives 16,561 training rows and 4,070 validation rows, that is 80/20 by engine and 80.3/19.7 by row.
3. **Constant features removed:** decided on training engines only. Removed features: `setting3, s1, s5, s10, s16, s18, s19`. This leaves 18 input features.
4. **Scaling:** `StandardScaler` fitted on training engines only, then applied to validation and test.
5. **Windows:** sliding windows of 30 cycles over each engine, and each window inherits the label of its final cycle. The 80 training engines give 14,241 sequences, the 20 validation engines 3,490. For the test set, only the last window of each engine is used, so there are 100 test sequences.
6. **Export:** there are three prepared-data files under this name, and they are not interchangeable. `project-neural.ipynb` writes `prepared_data.npz` in its working directory with the uncapped target; that is the data behind the results in Section 5 and in the report. `notebooks/prepared_data.npz` is written by notebook 02 and used only inside that notebook; its target is also uncapped. `artifacts/prepared_data.npz` is built by `src/data.py` (`prepare_dataset` then `save_dataset`) and is the file notebooks 03, 04 and 06 read; its target is capped at 125 cycles, because `configs/default.json` sets `rul_cap` to 125. None of the three is stored in git, and all are rebuilt from `data/`.
7. **Two validation sets:** Member 2's protocol draws one pre-failure cutoff per validation engine, which gives 20 windows whose labels run from 6 to 187 cycles. From Member 5 on, the selection set is ten cutoffs per validation engine, 200 windows, which covers the pre-failure regime far better. Every neural selection decision in Section 5.2 uses the 200-sample set; the twenty cutoffs are still reported beside it.
8. **Validation protocol:** validation data is kept separate from training, and the test set is used for final evaluation, not model selection.

## 5. Results

### 5.1 Baseline and neural network comparison

Implemented in `src/models.py` and `src/evaluate.py`, and run from the project notebooks. The three baselines use the flattened input window (540 values). Hyperparameters are selected using validation data.

| Model | Test RMSE | Test MAE | Test R² | Test NASA score |
|---|---:|---:|---:|---:|
| Trivial (always predicts the mean training RUL, 94.75) | 45.791 | 36.616 | -0.214 | 73,242.892 |
| Ridge Regression (alpha = 1000) | 26.108 | 22.420 | 0.605 | **3,199.729** |
| Random Forest (100 trees) | 25.304 | 18.939 | 0.629 | 4,533.579 |
| Model A, SimpleRNN (6,369 parameters) | 26.987 | 19.622 | 0.578 | 8,426.558 |
| Model B, LSTM (34,209 parameters) | 26.205 | 18.851 | 0.602 | 7,240.235 |
| Model C, GRU (26,081 parameters) | **25.139** | **18.477** | **0.634** | 3,373.092 |

These are uncapped-target results; an earlier run with the target capped at 125 cycles gave different values. The baseline hyperparameters were chosen on the twenty validation cutoffs only: Ridge over five penalties, where RMSE falls from 26.562 at alpha = 0.1 to 26.451 at alpha = 1000, so alpha = 1000 was selected; and a Random Forest of 100 trees with `max_features` set to the square root of 540 (about 23 features at every split) and at least three samples per leaf.

The GRU is the best model in this comparison on RMSE, MAE and R². Ridge has the best NASA score. Both RMSE and NASA score are reported because they measure different aspects of prediction error: the LSTM's 7,240 and the SimpleRNN's 8,427 are far worse than their RMSE ranking suggests, because both over-predict the engines with the most remaining life.

### 5.2 Experiments and optimization (Member 5)

Implemented in `notebooks/05_experiment_optimization.ipynb` and, in the consolidated notebook, from Parts 1 to 13. This stage builds the larger selection set, compares recurrent architectures, tunes the training configuration one factor at a time, crosses optimisers with learning rates, performs ablation studies, demonstrates a manual training step with `tf.GradientTape`, and evaluates the final configuration across three random seeds. Every decision here is made on validation data.

**Architecture comparison (200-sample selection set, two seeds per cell):** LSTM achieved a mean selection RMSE of 26.529 with a standard deviation of 0.536, and GRU 26.500 with 0.860. The GRU wins by 0.029 cycles, two orders of magnitude below either standard deviation, so the two cells are indistinguishable on this data. GRU was carried forward because it carries 26,081 parameters against the LSTM's 34,209 at identical depth and width, which is a reason to prefer it that does not depend on the metric.

**One-factor tuning:** four factors were varied independently against the reference configuration, each over three or four values and averaged over two seeds. The cells in bold are the levels that were selected.

| Study | Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|---|
| Learning rate | 3e-4: 26.626 (0.751) | **1e-3: 26.500 (0.860)** | 3e-3: 27.916 (1.100) | |
| Batch size | **128: 26.456 (0.185)** | 256: 26.500 (0.860) | 512: 26.993 (1.058) | |
| Optimiser | SGD: 30.916 (0.432) | SGD + momentum: 26.938 (0.524) | **RMSprop: 25.984 (0.649)** | Adam: 26.500 (0.860) |
| Width (units 1 / 2) | 32/16: 27.160 (0.313) | **64/32: 26.500 (0.860)** | 128/64: 27.142 (0.575) | |

Each cell is the mean selection RMSE over two seeds, with the standard deviation in brackets.

Three patterns are worth stating. Optimisation speed separates the optimisers far more than accuracy does: plain SGD and SGD with momentum both run the full 100 epochs without triggering early stopping, in 56.8 s and 58.3 s, while RMSprop and Adam converge in 43.5 and 17.0 epochs. Capacity is not the constraint: the widest network has 95,137 parameters, 3.6 times the reference, and a worse selection error, while the narrowest has 7,681 and is worse by 0.66 cycles. And the two validation sets disagree on learning rate and batch size, each time favouring the smaller, noisier set for the model with the most training.

**Optimiser by learning-rate grid:** because a learning rate is only meaningful relative to its optimiser, the four optimisers were then crossed with the four rates. SGD improves monotonically across the grid, from 44.928 at 1e-4 to 28.751 at 3e-3, and is still improving at the top, which is why it needed the full 100 epochs. SGD with momentum behaves the same way, 30.908 down to 26.425. RMSprop has a clear interior optimum at 1e-3 (25.984), the lowest value anywhere in the study.

**Selected configuration:** the best level of each factor was combined (RMSprop at 1e-3, batch 128, width 64/32) and the combination was compared with the untouched reference rather than assumed to be better. It wins on the selection set, 25.466 against 26.500, an improvement of 1.03 cycles, so it is the configuration that proceeds to the ablations and the final seeds. The frozen configuration is a two-layer GRU of 64 and 32 units, dropout 0.2, a 16-unit ReLU head, RMSprop at 1e-3, gradient clipping at norm 1.0, batch size 128, early stopping with patience 10 restoring the best weights, at most 100 epochs, MSE on RUL/332, the cycle feature retained, 26,081 parameters. One caveat belongs in the record: the combination's spread across seeds is 1.691, double the reference's 0.860, while the gain in the mean is 1.03, so a variance-penalised rule might have kept the reference.

**Ablation studies:** five components were removed from the final configuration one at a time, each retrained with the same two seeds. Removing dropout increased selection RMSE from 25.466 to 27.470 (cost 2.003), which is the largest cost of any component. Using one recurrent layer increased it to 26.538 (1.072). Removing the cycle feature increased it to 26.526 (1.060), so the network is not merely counting time. Removing gradient clipping changed nothing at all (25.466, identical to the reference to three decimals), which means the gradient norm never exceeded 1.0 and clipping never bound in that run: a null result about this regime, not evidence that clipping is unnecessary. Disabling early stopping gave the worst configuration by a wide margin, 31.623 (6.157), with a spread of only 0.062 after 100 epochs.

**Manual training step:** one step is written out explicitly with `tf.GradientTape`. On a batch of 256 windows the loss falls from 0.141443 to 0.133588 in a single step, with a pre-clipping gradient norm of 1.4274, which incidentally shows that clipping does bind at initialisation, just not once training has settled. Three epochs of this manual loop bring the mean training MSE on the scaled target from 0.052489 to 0.020896.

**Final three-seed results:** the frozen configuration was trained with seeds 42, 123 and 2026, with the seed set before the model is built so that the initial weights, not only the shuffling, differ between runs. Seed 2026 has the lowest selection error and is the model saved for deployment; the test results chose nothing.

| Seed | Val-sel RMSE | M2-set RMSE | Val R² | Test RMSE | Test MAE | Test R² | Test NASA |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | 24.270 | 16.827 | 0.894 | 25.945 | 19.412 | 0.610 | 3,870.935 |
| 123 | 26.662 | 20.428 | 0.844 | 27.540 | 20.776 | 0.561 | 5,233.357 |
| 2026 | 23.416 | 13.823 | 0.929 | **22.645** | **17.263** | **0.703** | **1,690.679** |
| Mean ± std | 24.783 ± 1.683 | 17.026 ± 3.307 | 0.889 ± 0.043 | 25.377 ± 2.496 | 19.151 ± 1.771 | 0.625 ± 0.072 | 3,598.324 ± 1,787.003 |

Val-sel RMSE is the metric every selection decision uses, measured on the 200-sample multi-cutoff set. The M2-set columns are the same runs scored on Member 2's twenty cutoffs, and the Val R² column belongs to that same twenty-cutoff set. Standard deviations use `ddof = 1`.

The seed spread is the most important number in this section. Test RMSE varies from 22.645 to 27.540 across three seeds of an identical configuration, a range of 4.90 cycles and a standard deviation of 2.496. Every architectural and tuning difference discussed above is smaller than that. The reading is not that the tuning failed but that single-seed comparisons on 100 engines cannot resolve differences below about two cycles.

### 5.3 Evaluation and deployment (Member 6)

Member 6 adds the final evaluation utilities, prediction interface, error-analysis outputs, and a demonstration application.

**Final deployment model:** GRU, Seed 2026, chosen because it had the lowest selection error on validation, not because it turned out best on test.

**Evaluation results recorded by the Member 6 evaluation script:**

| Metric | Result |
|---|---:|
| MAE | 17.2633 |
| RMSE | 22.6454 |
| R² | 0.7030 |
| NASA Score | 1690.6788 |

These values are the results recorded for the Member 6 evaluation run. They are kept separate from the Member 5 three-seed summary because the evaluation runs and reported summaries are distinct.

**Member 6 deliverables:**

- `src/predict.py`: the prediction helper. It loads the saved model and its configuration on import, resolves the feature order from the configuration rather than assuming it, accepts one sequence or a batch, and returns RUL in cycles. Its paths are resolved from the file's location, so it works from any working directory.
- `src/evaluate_deployment.py`: Member 6's standalone evaluation: MAE, RMSE, R², and NASA score, saved to a CSV file.
- `src/evaluate.py`: the shared evaluation helpers (metric functions with an explicit length check, plots, worst-engine table) used by notebooks 03 and 04.
- `src/app.py`: a small Streamlit interface that opens on a list of four ready engines from `demo_inputs/` and shows the prediction beside the true value and the difference. It also accepts an uploaded file, a raw CSV or a `.npy`/`.npz` array, and validates that it holds one sequence of thirty time steps.
- `Live Demo` :[Open Streamlit App] (https://nasa-predictive-maintenance-rul-clhucnr8ejmkjnxxc9zdv9.streamlit.app/)
- `requirements.txt`: lists the Python packages required by the project.
- `experiments/member6/`: stores Member 6 evaluation and analysis outputs. It is created when `notebooks/06_Evaluation_and_Deployment.ipynb` runs, so it is not in the repository until then.

**Model size and speed:** the selected model is 0.2355 MB. One batched call over all 100 test sequences takes 0.1102 s, and the mean of 100 single-sequence calls is 89.05 ms. The two figures measure different things: a single engine at a time pays a fixed dispatch cost that a batch amortises, and 26,081 parameters over thirty time steps is a trivial computation on any modern CPU, so the per-engine figure is dominated by call overhead.

**Input note for the demo:** the application accepts a raw `.csv` window or a prepared `.npy`/`.npz` sequence and checks that it holds one sequence of thirty time steps. The prediction function it calls expects input that has already been scaled with the training scaler and cut into a thirty-cycle window; the raw-CSV path applies the scaler saved in `models/member5/preprocessing.joblib` before predicting. Persisting that boundary and accepting raw sensor frames directly would be the next step for a production tool.

### 5.4 Error analysis (Member 6)

The selected model's error, predicted minus actual, is centred slightly above zero with a long right tail: the typical error is small and the occasional error is optimistic, which is the direction the asymmetric NASA score punishes most. Grouping the 100 test engines by absolute error, 28 are predicted within 5 cycles, 26 within 5 to 15, and 46 are off by more than 15, so almost half the fleet gets a prediction a planner would not act on directly.

The worst cases are dominated by engines with a large true remaining life: engine 111 predicted at 165.51 (error 54.51), engine 63 at 116.37 (53.37) and engine 107 at 159.97 (52.97). Sixteen of the twenty rows the notebook prints are over-predictions, and the four under-predictions are the exception (137 predicted at 86.28, 85 at 48.19, 114 at 77.30 and 126 at 94.16). The pattern is the baselines' compression inverted: with an uncapped target whose mean is 94.75 and maximum 332, the model has learned that high labels are common and shades predictions toward the middle of the training range, which for a healthy engine means predicting more life than it has. One engine recurs in the deployment checks: the first test engine has a true remaining life of 112 cycles and is predicted at 155.24, an error of 43.24.

## 6. How to run

`project-neural.ipynb` at the repository root is the record of the whole project: Members 1 to 6 in one kernel, from the raw CSV files to the deployment files, executed with TensorFlow 2.21.0. Every number in this README and in the report is an output of it. It looks for `PM_train.csv`, `PM_test.csv` and `PM_truth.csv` in a `data/` folder next to it, next to the notebook itself, or in a Kaggle input folder, so no absolute path has to be edited. The steps below run the same pipeline as the per-member notebooks in `notebooks/`, which are the earlier record of each work package.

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

`--model` takes `simplernn`, `lstm`, `gru` or `all`, and `--seed` and `--max-epochs` override `configs/default.json`. It writes the model to `models/model_<arch>.keras`, the parameter counts to `experiments/runs/param_counts_<arch>.csv`, and appends a row to `experiments/experiment_log.csv`. This path goes through `src/data.py`, so it uses the target capped at 125 cycles set by `rul_cap` in `configs/default.json`, and its numbers are not the uncapped ones reported above.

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
├── project-neural.ipynb          # consolidated notebook, Members 1 to 6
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
│   ├── experiment_log.csv
│   └── member5/
│       ├── study_{learning_rate,batch_size,optimizer,width}.csv
│       ├── optimizer_lr_results.csv
│       ├── configuration_comparison.csv
│       ├── ablation_results.csv
│       ├── final_validation_selection_results.csv
│       ├── final_test_results.csv
│       ├── final_test_summary.csv
│       └── history_{keys,seed_42,seed_123,seed_2026}.csv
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
│   ├── Project_Report.pdf        # the 10-page report this README follows
│   ├── NASA_RUL_Presentation.pdf
│   └── section_baselines.md
└── data/
    └── download_data.py
```

`prepared_data.npz` (in any of its three forms), `experiments/member6/`, `experiments/runs/`, `evaluation_results/` and the trained baseline and Model A/B/C files are produced when the notebooks run, so they are not part of the repository. The files that are in the repository are the ones listed above.

## 8. Project status

| Milestone | Status |
|---|---|
| 1. Topic settled (problem, dataset, metric, roles) | Done |
| 2. Baselines ready (EDA, leak-free preprocessing, two baselines) | Done |
| 3. Neural Networks (3 architectures, initial curves) | Done |
| 4. Tuning, ablations, three-seed final results | Done |
| 5. Evaluation and deployment utilities (Member 6) | Done: the notebook runs from a fresh clone and the demo loads the saved model |
| Final integration: repository, report, and slides | Done |

### Known limitations

The results support a narrower claim than the headline RMSE suggests. A small stacked GRU, tuned on validation data with a properly sized selection set, predicts remaining life on FD001 about as well as the best classical model and much better than a constant. The broader claim, that recurrence is the right tool here, is not supported: a Random Forest on 540 flattened features lands inside the neural seed noise, and a linear model within 0.80 cycles of it.

1. **Validation does not match test.** The three neural models score between five and twelve cycles worse on the test engines than on the twenty-cutoff validation set, while Ridge and the Random Forest are within half a cycle of theirs, because the cutoffs come from engines observed to failure.
2. **The test set is small and the seed noise is large.** Any difference below about two cycles in this project should be read as a tie, including the GRU's 0.65% margin over the Random Forest and the 0.029-cycle margin that chose the GRU over the LSTM.
3. **The uncapped target mismatches the operational question.** Squared error on an uncapped label is dominated by early life, when the remaining life is large and the decision is not urgent.
4. **The error profile is asymmetric in the dangerous direction.** The largest errors are over-predictions, and no loss used here penalises that directly; the NASA score only measures it afterwards.
5. **One subset, one operating condition.** Only FD001 was used, and the pipeline as built does not handle the multi-condition subsets without a regime-normalisation step.
6. **Several hyperparameters were fixed rather than searched.** The 30-cycle window was never ablated, the architecture space was limited to two layers and three widths, and dropout was tested only at 0.2 and 0.
7. **The deployment expects preprocessed input and gives no uncertainty estimate.** Every output is a point estimate, and given the long right tail of the error distribution an interval would be more useful to a planner than a single number.

## 9. Team

| Member | Name | GitHub | Work package |
|---|---|---|---|
| 1 | *Rahma Ahmed* | *@ra3944944-crypto* | Data and preprocessing |
| 2 | *Yomna Ayman* | *@yomna-0* | Classical baselines |
| 3 | *Salma Waleed* | *@SalmaWaleed-28* | Model A (SimpleRNN) |
| 4 | *Malak Mahmoud* | *@malakmahmoud0006-cell* | Models B and C (LSTM, GRU) |
| 5 | *Heba Mohammed* | *@heba-mansour6* | Experiments and optimisation |
| 6 | *Noor Refaat* | *@NoorRefaat2006* | Evaluation and deployment |

Two conventions are shared by all six parts of the notebook: every model choice is made on validation data and the test set is opened once, and one experiment log records the identifier, date, author, model, hyperparameters, seed, training time, parameter count and metrics of every run.

## 10. References

1. Saxena, A., Goebel, K., Simon, D., and Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. Proceedings of the International Conference on Prognostics and Health Management (PHM 2008), Denver, CO.
2. Saxena, A., and Goebel, K. (2008). C-MAPSS data set. NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
3. Saxena, A., Celaya, J., Saha, B., Saha, S., and Goebel, K. (2010). Metrics for offline evaluation of prognostic performance. International Journal of Prognostics and Health Management, 1(1), 4-23.
4. Hochreiter, S., and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.
5. Cho, K., van Merrienboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. Proceedings of EMNLP 2014, 1724-1734.
6. Chung, J., Gulcehre, C., Cho, K., and Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. NIPS 2014 Workshop on Deep Learning.
7. Bengio, Y., Simard, P., and Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. IEEE Transactions on Neural Networks, 5(2), 157-166.
8. Heimes, F. O. (2008). Recurrent neural networks for remaining useful life estimation. Proceedings of the International Conference on Prognostics and Health Management (PHM 2008), Denver, CO.
9. Kingma, D. P., and Ba, J. (2015). Adam: a method for stochastic optimization. International Conference on Learning Representations (ICLR 2015).
10. Tieleman, T., and Hinton, G. (2012). Lecture 6.5: RMSprop: divide the gradient by a running average of its recent magnitude. COURSERA: Neural Networks for Machine Learning.
11. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. Journal of Machine Learning Research, 15, 1929-1958.
12. Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. Technometrics, 12(1), 55-67.
13. Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.
14. Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.
15. Abadi, M., et al. (2016). TensorFlow: a system for large-scale machine learning. Proceedings of the 12th USENIX Symposium on Operating Systems Design and Implementation (OSDI 2016), 265-283.
16. Gugulothu, N., Tv, V., Malhotra, P., Vig, L., Agarwal, P., and Shroff, G. (2017). Predicting remaining useful life using time series embeddings based on recurrent neural networks. Proceedings of the KDD 2017 Workshop on Machine Learning for Prognostics and Health Management.
