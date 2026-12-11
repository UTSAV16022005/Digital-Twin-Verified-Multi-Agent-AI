# Aerospace Health Management Digital Twin

This research prototype explores aerospace fault monitoring, diagnosis, remaining-useful-life prediction, recovery planning, and rule-based safety checks using data-driven models and coordinated components. It is experimental: recovery-action effects remain assumptions and do not establish physical safety.

## Current scope

The project retains its C-MAPSS Digital Twin prototype and adds a separate RUL
comparison across C-MAPSS and NASA Turbofan Simulation-2. The existing
random-forest window-summary prognostics model is retrained independently on
each dataset. PHM North America 2024 is a separate branch for its supplied
`faulty` and `trq_margin` targets. SECOM is excluded from active benchmark
commands and main results because it is semiconductor pass/fail data; its raw
files remain untouched.

- The RUL comparison covers all four C-MAPSS subsets (FD001–FD004) and the audited NASA `N-CMAPSS_DS02-006.h5` experiment.
- PHM 2024 does not enter the RUL, sequence Digital Twin, or recovery-planning pipelines.
- Recovery actions are not learned from these datasets. Action effects in the C-MAPSS prototype remain assumptions; the results do not establish physical safety.

## Architecture implementation

1. **Data preprocessing**: validation, sensor selection, normalization, feature engineering, and time windows.
2. **Monitoring agent**: healthy-state reconstruction and anomaly scoring.
3. **Diagnosis agent**: degradation or fault-state classification with an interpretable baseline.
4. **Prognostics agent**: Remaining Useful Life prediction with window-summary and sequence models.
5. **Recovery planning agent**: candidate action generation and ranking.
6. **Digital Twin**: current-state estimation and next-state simulation under candidate actions.
7. **Safety verifier**: deterministic constraints that reject unsafe actions.
8. **Closed-loop evaluation**: telemetry update, state update, twin update, and repeat.

## Research quality rules

- Split by engine unit, never by random rows.
- Fit preprocessing transforms on training units only.
- Keep a simple baseline before adding deep learning or reinforcement learning.
- Report metrics, uncertainty, failure cases, and ablations.
- Treat the safety verifier as a hard constraint layer, not as an LLM opinion.

## First milestone

Run the following commands and confirm the raw data before creating training windows:

```powershell
python -m scripts.audit_cmapss
python -m scripts.profile_fd001
python -m scripts.train_rul_baseline
python -m scripts.evaluate_fd001_test
python -m scripts.run_monitoring_baseline
```

## LSTM monitoring agent

The project contains the architecture-aligned LSTM autoencoder in
`src/lstm_monitoring.py`. It trains only on early-life healthy windows, fits its
scaler on fit engines, selects the checkpoint and calibrates its threshold on a
separate calibration-engine group, and reports on held-out validation engines
and the official test engines. It confirms alerts after persistent
above-threshold windows. The PCA implementation remains a separate classical
baseline for comparison.

The monitoring agent supports a CPU PyTorch backend and a deterministic NumPy
fallback. The current environment successfully trained the LSTM autoencoder
with PyTorch 2.15.0+cpu. Install the core requirements and, where permitted,
the CPU PyTorch wheel:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__)"
python -m scripts.train_lstm_monitoring
```

The latest CPU PyTorch run detected degradation on 84.8% of the 33 official
test engines that had degraded windows, with 4.36% healthy-window false alarms
and 65-cycle median lead time. Validation engine detection was 100% with a
52-cycle median lead time. On the same split and alert protocol, PCA detected
2% of those test engines. These are C-MAPSS anomaly-monitoring results, not
physical fault diagnosis or evidence of deployment safety. The run report is
`reports/generated/lstm_monitoring_verified/fd001_lstm_monitoring.json`.

The official PyTorch installer supports Windows and provides a CPU-only wheel;
see [PyTorch Start Locally](https://pytorch.org/get-started/locally/). If native
libraries are restricted in another environment, the training script records
the import diagnostic and falls back to the NumPy implementation.

## Diagnosis Agent

The integrated diagnosis agent classifies project-defined health states
(`healthy`, `degraded`, `critical`) from RUL-derived labels. FD001 and FD004 do
not provide sensor-level physical fault labels, so this agent does not claim
component fault identification. A separate experimental classifier recognizes
only controlled, project-generated sensor corruptions; its labels are synthetic
and are not physical fault labels.
The health-state learner applies inverse-frequency sample weights so the
project-defined healthy, degraded, and critical classes contribute evenly.
The synthetic corruption experiment also generates balanced class counts and
reports per-class precision and recall.

The project thresholds are healthy when RUL > 125 cycles, degraded when
25 < RUL <= 125, and critical when RUL <= 25. These are project-defined labels
derived from RUL, not NASA-provided health or physical fault labels.

```powershell
python -m scripts.train_diagnosis_baseline
```

## Digital Twin prototype

The first Digital Twin learns a one-step telemetry transition from training
engines and simulates explicit action assumptions for what-if analysis. It does
not claim to reproduce a physical engine or learn recovery effects from C-MAPSS,
because C-MAPSS contains no action/outcome data. A later planner will consume
these outcomes, and a separate safety layer will enforce mission constraints.

```powershell
python -m scripts.demo_digital_twin
```

## Recovery Planning Agent prototype

The first planner simulates the registered actions through the Digital Twin,
rejects outcomes that violate hard constraints or exceed the configured risk
budget, and ranks the remaining actions with an auditable weighted objective.
It is a constrained planner, not a PPO policy yet. PPO can be evaluated later
after the Twin has a validated transition environment.

```powershell
python -m scripts.demo_recovery_planner
```

## Prognostics Agent and integrated pipeline

The formal `PrognosticsAgent` defaults to a Random Forest RUL model and also
supports XGBoost, Ridge, a naive baseline, NumPy LSTM, PyTorch CNN, and PyTorch
Transformer models. Its uncertainty bounds are calibrated on held-out engines.
The integrated demo passes predicted RUL into the Digital Twin; ground-truth
RUL is recorded only for evaluation and is not used by the Twin or planner.

```powershell
python -m scripts.train_prognostics_agent
python -m scripts.demo_agent_pipeline
```

To train a sequence-model option with the same agent interface, use
`python -m scripts.train_prognostics_agent --model-type lstm` (or choose
`pytorch_cnn` or `pytorch_transformer`). For model selection, use the grouped
training-only experiment below; it compares all six model candidates and the
cycle-feature RF across five engine-disjoint folds.

## Safety Verification and closed loop

The safety layer independently checks every Twin outcome against hard limits on
failure risk, model uncertainty, projected drift, Twin constraint violations,
shutdown policy, and basic validity of the predicted state, RUL, horizon, and
mission cost. It also rejects invalid verifier thresholds at configuration
time. The closed-loop demo passes Monitoring, Diagnosis, Prognostics, Digital
Twin, Planning, and Safety results through one auditable decision step.
Prognostics uncertainty is calibrated on held-out development engines; the
nominal RUL and symmetric conformal interval are reported, while the Twin plans
from a one-sided lower 95% bound calibrated on overestimation residuals. The
orchestrator abstains with no action when telemetry is shorter than its
configured window or uncertainty has not been calibrated.

```powershell
python -m scripts.demo_closed_loop
```

## Adversarial safety tests and FD004 evaluation

Safety tests cover high failure risk, high uncertainty, excessive projected
drift, Twin-reported violations, and a disabled-shutdown policy. FD004 is the
harder C-MAPSS subset with multiple operating conditions and degradation modes;
its evaluation remains health-state and prognostics-focused because public
fault-type and action-outcome labels are unavailable.

```powershell
python -m unittest discover -s tests -v
python -m scripts.evaluate_fd004_pipeline
python -m scripts.evaluate_safety_verifier
```

The Safety Verifier evaluation checks a fixed set of synthetic boundary and
malformed-input scenarios. It measures whether the deterministic rules behave
as specified; it is not an empirical safety rate and does not establish that
the simulated Twin or its actions are physically safe. It writes
`safety_verifier_scenarios.json` and `safety_verifier_scenarios.csv` under
`reports/generated/`.

## Closed-loop development evaluation

To evaluate decisions across held-out engines and fixed telemetry milestones,
run:

```powershell
python -m scripts.evaluate_closed_loop_development
```

This uses FD001 and FD004 training trajectories only, split by engine into
60% fitting, 20% uncertainty calibration, and 20% decision evaluation. The
calibration group has at least 19 engines, enough for a finite 95% conformal
order statistic. Because calibration points are selected across RUL ranges,
empirical coverage is also checked separately at held-out cycle milestones;
the quantile alone is not a guarantee for every operating regime. The
evaluation reports recommendations,
safety rejections, abstentions, action counts, and
RUL errors at cycles 10, 20, 30, 60, 90, and 120. Actual RUL labels are withheld
from agents and used after each decision for scoring. Repeated-milestone rate
and RUL intervals resample engines as clusters; single-milestone rates use
Wilson intervals across independent engines. The JSON summary and state-level
CSV are saved under `reports/generated/`.
This describes the prototype's behavior under its configured rules; C-MAPSS has
no recovery-action outcomes, so it does not validate the Digital Twin's action
effects or establish operational safety. The Twin models controlled shutdown
as a frozen, zero-risk state and the current policy permits it, so a zero
`no_safe_action` rate reflects that built-in fallback and is not evidence that
every operating action is safe.

To diagnose FD004 RUL errors and identify the calibration residual setting the
planning margin, run:

```powershell
python -m scripts.analyze_fd004_rul_errors
```

This reuses the saved fit/calibration/evaluation engine split, reports errors by
cycle, actual-RUL band, and operating-setting cluster, and writes the selected
calibration residual for each calibration engine. It does not load official
test files. Outputs are saved as `fd004_rul_error_diagnostics.json` and related
CSV files under `reports/generated/`.

To compare the 30-cycle RF, 40-cycle RF, operating-condition-normalized RF,
and NumPy LSTM without selecting on the calibration or final evaluation engines,
run:

```powershell
python -m scripts.compare_fd004_prognostics_models
```

This performs five engine-grouped folds using only the fit-engine group. It
compares common fixed-cycle milestones and reports engine-clustered confidence
intervals. Outputs are saved as `fd004_model_selection_cv.json`,
`fd004_model_selection_metrics.csv`, and
`fd004_model_selection_oof_predictions.csv` under `reports/generated/`.

To test whether the FD004 life-stage bias can be corrected without using the
reserved calibration or final evaluation engines, run:

```powershell
python -m scripts.evaluate_fd004_bias_calibration
```

This uses nested engine-grouped folds within the fit-engine group. An isotonic
mapping is learned from inner out-of-fold predictions and assessed on outer
held-out engines at fixed cycle milestones. It is an experiment and does not
change the production prognostics model. Results are written to
`fd004_bias_calibration_cv.json` and related CSV files under `reports/generated/`.

To test an explicit engine-age input against the same RF30 baseline using only
fit-engine grouped folds, run:

```powershell
python -m scripts.evaluate_fd004_cycle_age_feature
```

The evaluation compares fixed-cycle out-of-fold predictions and keeps the
calibration and final evaluation engine groups reserved. Outputs are saved as
`fd004_cycle_age_feature_cv.json` and
`fd004_cycle_age_feature_oof_predictions.csv`.

To compare this candidate once on the previously reserved calibration and
decision-evaluation engines, run:

```powershell
python -m scripts.evaluate_fd004_cycle_age_holdout
```

The cycle feature reduced decision-state MAE from 58.60 to 54.25 cycles on the
50 held-out FD004 engines, but the paired engine-level 95% confidence interval
for the improvement includes zero (−8.872 to +0.001 cycles). Planning lower-bound
coverage also fell from 98.5% to 92.0%. Therefore
`PrognosticsConfig.include_cycle_feature` is opt-in and remains `False` by
default after this single holdout comparison. Outputs are saved as
`fd004_cycle_age_holdout.json` and `fd004_cycle_age_holdout_states.csv`.

To explore age-conditioned safety margins for the cycle-feature model, run:

```powershell
python -m scripts.evaluate_fd004_cycle_conditioned_calibration
```

This estimates a separate one-sided 95% overestimation margin at cycles 30, 60,
90, and 120 using the calibration engines; other cycles use the pooled margin.
On the already-inspected development holdout, observed coverage at those
milestones changed from 96%, 86%, 90%, and 96% with the pooled margin to 98%,
92%, 100%, and 98% with milestone margins. RUL predictions and MAE did not
change; the planning bounds became more conservative, increasing simulated
controlled-shutdown recommendations from 10 to 41. Cycle 60 remained below the
nominal 95% coverage level, so this remains an exploratory, opt-in calibration
mode rather than a validated safety guarantee. The experiment reuses the prior
development holdout and is not an independent confirmation. Outputs are saved
as `fd004_cycle_conditioned_calibration.json` and
`fd004_cycle_conditioned_calibration_states.csv`.

To estimate the cycle-feature and milestone-margin results across engine groups,
run:

```powershell
python -m scripts.evaluate_fd004_cycle_conditioned_cv
```

This uses five outer engine-group folds. Each fold separates approximately
60% of engines for fitting, 20% for margin calibration, and 20% for evaluation;
every engine appears in an evaluation fold once. Across FD004, RF30 MAE was
54.82 cycles and RF30 with cycle age was 48.44 cycles. The paired engine-level
MAE improvement was 6.38 cycles (95% CI 4.38–8.34). Milestone margins raised
engine-averaged lower-bound coverage from 92.5% to 95.2%; the paired increase
was 2.7 percentage points (95% CI 1.6–4.0). Per-cycle coverage with milestone
margins was 94.4%, 95.6%, 95.6%, and 95.2% at cycles 30, 60, 90, and 120. This
evaluates RUL and its lower bound, not Digital Twin action outcomes. Outputs are saved as
`fd004_cycle_conditioned_cv.json` and
`fd004_cycle_conditioned_cv_predictions.csv`.

The same grouped evaluation on FD001 is available with:

```powershell
python -m scripts.evaluate_fd001_cycle_conditioned_cv
```

Across its 100 engines, cycle age reduced MAE from 39.52 to 34.84 cycles; the
paired improvement was 4.68 cycles (95% CI 2.99–6.35). Pooled-margin coverage
was 96.8%, while milestone-specific margins gave 95.0%; their paired coverage
difference was −1.75 percentage points (95% CI −4.25 to +0.50). Milestone
coverage on FD001 was 95%, 99%, 93%, and 93% at cycles 30, 60, 90, and 120.
This supports the cycle feature as an accuracy candidate on both subsets, while
showing that the milestone-margin benefit seen on FD004 does not carry over to
FD001. Keep the feature opt-in and choose calibration by subset only after the
final evaluation protocol is locked. Results are saved as
`fd001_cycle_conditioned_cv.json` and
`fd001_cycle_conditioned_cv_predictions.csv`.

The FD004 evaluation saves `reports/generated/fd004_terminal_engine_errors.csv`
with one held-out terminal prediction per scored engine. `signed_error` is
predicted RUL minus actual RUL, so a positive value means the model
overestimated remaining life. The JSON report gives the scored-engine count;
engines shorter than the 30-cycle input window are listed in
`reports/generated/fd004_unscored_test_engines.csv` and are excluded from the
terminal metrics. Use these reports to inspect errors and coverage; do not tune
model choices against the official test results.

## Grouped validation and ablations

For repeatable model comparisons, run the engine-level cross-validation and
feature/window/model ablation suite:

```powershell
python -m scripts.run_research_evaluation
```

This uses five `GroupKFold` folds on FD001 training engines and a separate
engine-level FD004 development split for operating-condition normalization
ablations. Scalers and feature selection are fit inside each fold. The official
test files are not loaded by this experiment. JSON summaries and per-engine CSV
outputs are saved under `reports/generated/`.

## Short-history and overestimation experiment

To study inputs shorter than the standard 30-cycle window, run:

```powershell
python -m scripts.evaluate_prognostics_robustness
```

This fits a variable-window model and fixed-window references on FD004 fit
engines, then evaluates 10–30-cycle prefixes on separate development engines.
It also measures a median-bias correction using engine-level cross-fitting. The
official test files are not loaded, and the correction is not applied to the
production agent. In the current run, raw prefix MAE ranged from about 63.6 to
68.0 cycles; the cross-fitted correction still ranged from about 55.6 to 61.9.
That is not reliable enough to use for decisions, so the main agent retains its
30-cycle minimum and abstains when history is shorter. Outputs are
`fd004_variable_history_summary.json` and
`fd004_variable_history_predictions.csv` under `reports/generated/`.

## Integrated LSTM prognostics and agent coordination

Install the optional XGBoost comparison dependency, then run the five-fold
engine-grouped comparison of the integrated PrognosticsAgent models:

```powershell
python -m pip install -r requirements-model-comparison.txt
python -m scripts.evaluate_prognostics_agent_models_cv
```

This compares RF, XGBoost, RF with engine-cycle age, the integrated NumPy LSTM,
a temporal CNN, and a Transformer. Each outer fold uses the same stride-5
windows and engine groups: approximately 51% for fitting, 9% for neural-model
early stopping, 20% for uncertainty calibration, and 20% for evaluation.
Preprocessing is fit on model-fit engines only. All prediction metrics and
paired comparisons use out-of-fold results from C-MAPSS training trajectories;
the official test files are not loaded.

| Model | FD001 MAE (cycles) | FD001 paired change vs RF (95% CI) | FD004 MAE (cycles) | FD004 paired change vs RF (95% CI) |
|---|---:|---:|---:|---:|
| RF | 37.31 | baseline | 54.67 | baseline |
| XGBoost | 36.96 | −0.35 [−1.42, 0.73] | 54.37 | −0.30 [−1.26, 0.67] |
| RF + cycle age | **33.42** | **−3.89 [−5.44, −2.31]** | **48.69** | **−5.98 [−7.75, −4.18]** |
| NumPy LSTM | 37.79 | +0.48 [−1.28, 2.23] | 54.18 | −0.48 [−2.52, 1.53] |
| Temporal CNN | 38.50 | +1.19 [−0.72, 3.08] | 55.79 | +1.12 [−1.36, 3.58] |
| Transformer | 38.55 | +1.24 [−0.58, 3.05] | 53.15 | −1.51 [−3.62, 0.62] |

The cycle-age RF has the clearest MAE improvement on both subsets, but its
FD004 calibrated lower-bound coverage is 93.4%, below the nominal 95% target;
it stays opt-in. The XGBoost, LSTM, CNN, and Transformer paired intervals include
zero on both subsets, so this run does not establish that they outperform the
standard RF. These are fixed-config model comparisons, not exhaustive tuning or
independent external validation. Reports include per-cycle metrics, per-engine
predictions, early-stopping epochs, and paired engine-bootstrap confidence
intervals under `reports/generated/`.

The role coordinator connects Monitoring, Diagnosis, Prognostics, the Twin,
Recovery Planning, and Safety Verification and writes a step-by-step trace:

```powershell
python -m scripts.demo_closed_loop
python -m scripts.evaluate_closed_loop_candidate_models
```

The closed-loop demo defaults to PCA for a classical monitoring comparison. To
run the same coordinator with the trained LSTM autoencoder monitor, use:

```powershell
python -m scripts.demo_closed_loop --monitor-backend lstm
```

The coordinator adapts both monitor outputs to a common anomaly score and alert
trace; the LSTM path uses the model saved by `train_lstm_monitoring`. The PCA
and LSTM demos save separate JSON traces:
`fd001_closed_loop_demo.json` and `fd001_closed_loop_demo_lstm.json`.

The integrated demo can run the same role sequence on any included C-MAPSS
subset (`FD001` through `FD004`) using the `--subset` option. For example, PCA
monitoring on FD002 is:

```powershell
python -m scripts.demo_closed_loop --subset FD002
```

To use the LSTM monitor on FD002, train and save a separate subset-specific
monitor first, then run the integrated demo:

```powershell
python -m scripts.train_lstm_monitoring --subset FD002 --model-dir models/fd002_lstm_monitoring_verified --report-dir reports/generated/fd002_lstm_monitoring_verified
python -m scripts.demo_closed_loop --subset FD002 --monitor-backend lstm
```

The diagnosis, prognostics, Twin, planner, and safety components are fitted or
configured from that subset for the demo. Output metrics and the selected
action can differ from FD001; use each subset's trace as a separate result.

The coordinator accepts telemetry only and rejects an input frame containing
the `rul` target. Diagnosis outputs are explicitly marked as RUL-derived health
bands. This is a deterministic, role-based agent system with auditable handoffs;
it is not an LLM or open-ended autonomous system. The closed-loop candidate
comparison reuses an already inspected development split and must be read as
development evidence. Its JSON and state-level results are written to
`reports/generated/closed_loop_candidate_models.json` and
`reports/generated/closed_loop_candidate_models_states.csv`.

## Synthetic sensor-fault experiment

To run the separate sensor-corruption classifier experiment, use:

```powershell
python -m scripts.evaluate_synthetic_fault_diagnosis
```

The experiment splits by engine and injects synthetic bias, drift, stuck-value,
and spike patterns into telemetry windows. It does not use the official C-MAPSS
test files. Current held-out-engine accuracy is 73.3% on FD001 and 81.4% on
FD004; macro-F1 is 0.743 and 0.816. Those metrics measure recognition of the
same documented family of generated corruptions under different held-out
engines and severity ranges. They do not measure diagnosis of physical engine
faults. The report includes per-class performance, calibration metrics,
confusion matrices, and engine-cluster bootstrap intervals in
`reports/generated/synthetic_fault_diagnosis.json`.

## Digital Twin validation and action sensitivity

Validate nominal next-cycle sensor prediction against persistence using
five-fold engine-grouped cross-validation:

```powershell
python -m scripts.evaluate_digital_twin_transition_cv
```

The current run reduces normalized sensor RMSE from 0.744 to 0.548 on FD001
(100 held-out engines) and from 1.415 to 0.999 on FD004 (249 held-out engines).
This checks one-step predictions along observed no-action trajectories. It does
not validate action counterfactuals or long-horizon simulation.

To see how assumptions about action benefits affect recommendations, run:

```powershell
python -m scripts.analyze_action_assumption_sensitivity
```

This compares no-benefit, telemetry-only, degradation-only, configured, and
amplified action-effect assumptions on the existing development engine split.
It reports action counts and how often recommendations change. C-MAPSS contains
no action/outcome data, so these results quantify planner sensitivity to its
assumptions and cannot establish that an action is effective or safe in a real
engine. In the current run, removing both assumed operating benefits changed
45.0% of FD001 and 55.7% of FD004 recommendations versus the configured case;
changing only the degradation assumption changed 44.2% and 55.3%. The JSON and
state-level CSV are saved under `reports/generated/`.

## Implementation status and limits

Implemented end-to-end for this benchmark: preprocessing; anomaly monitoring;
RUL-band diagnosis; RF and LSTM prognostics; recovery candidate generation and
ranking; a learned nominal Twin transition; independent deterministic safety
checks; a telemetry-only coordinator; and closed-loop evaluation. Reports cover
engine-grouped validation, uncertainty, model comparisons, and sensitivity.

Still outside what these public labels can establish: physical component-fault
diagnosis, learned action effects, long-horizon counterfactual accuracy,
operational aerospace safety, or an RL policy trained against real outcomes.
The current planner is a transparent constrained heuristic, not PPO. The
current model comparison covers RF, XGBoost, RF with engine age, NumPy LSTM,
CNN, and Transformer prognostics. Those comparisons use fixed configurations;
broader hyperparameter search, physical fault labels, measured action effects,
and independent external validation remain future research work.

## Separate dataset evaluation

Use the dataset router for the current experiments. Each adapter keeps its own
fields and labels; there is no pooled score across RUL, classification, and
regression tasks.

| Dataset | Supported evaluation | Split basis | Twin / action planning |
| --- | --- | --- | --- |
| NASA C-MAPSS FD001–FD004 | RUL in cycles; existing project health-state experiments remain separate | Engine IDs | Existing prototype only; action effects are assumptions |
| NASA Turbofan Simulation-2, DS02-006 | RUL in flight cycles | Official unit IDs | Not evaluated |
| PHM North America 2024 | Separate `faulty` classification and `trq_margin` regression | Labeled rows grouped by identical seven-feature inputs | Not supported |

The runner uses the existing `PrognosticsAgent` random-forest window-summary
model for both RUL datasets. It uses a 30-cycle window, 150 trees, leaf size 2,
`max_features=0.7`, and seed 42. Each dataset gets its own fitted model.
Feature dimensions and meanings differ, so weights are not transferred. Feature
scaling and constant-column removal are fitted on training units only. No final
test units are used for tuning.

### NASA Simulation-2 archive audit

NASA describes this dataset as C-MAPSS-generated degradation under recorded
commercial-aircraft flight conditions, not independent real-fleet failure
data ([NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/); [direct Simulation-2 archive](https://phm-datasets.s3.amazonaws.com/NASA/17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2.zip)).
The downloaded archive is stored in the ignored directory
`data/raw/nasa_turbofan_ds2/`. It contains ten separate HDF5 variants, a
notebook, and a PDF. The audit found nine HDF5 files openable; the sibling
`N-CMAPSS_DS08d-010.h5` is truncated by 32 bytes and is not used. The selected
`N-CMAPSS_DS02-006.h5` is the DS02 variant documented by its bundled notebook
and PDF. The variants are not combined.

| HDF5 arrays | Fields | Meaning and units from the bundled documentation |
| --- | --- | --- |
| `A_dev`, `A_test` | `unit`, `cycle`, `Fc`, `hs` | Unit and flight-cycle IDs plus flight-condition and health-state metadata; excluded from model inputs |
| `W_dev`, `W_test` | `alt`, `Mach`, `TRA`, `T2` | Altitude (ft), Mach (dimensionless), throttle resolver angle (%), ambient temperature (°R) |
| `X_s_dev`, `X_s_test` | `T24`, `T30`, `T48`, `T50`, `P15`, `P2`, `P21`, `P24`, `Ps30`, `P40`, `P50`, `Nf`, `Nc`, `Wf` | Physical sensors: temperatures (°R), pressures (psia), shaft speeds (rpm), fuel flow (pps). The PDF does not separately state a unit for `P2`. |
| `X_v_dev`, `X_v_test` | `T40`, `P30`, `P45`, `W21`, `W22`, `W25`, `W31`, `W32`, `W48`, `W50`, `SmFan`, `SmLPC`, `SmHPC`, `phi` | Virtual sensors: temperature (°R), pressure (psia), flows (pps or lbm/s as listed in the PDF), dimensionless stall margins, and `phi` (pps/psi) |
| `T_dev`, `T_test` | `fan_eff_mod`, `fan_flow_mod`, `LPC_eff_mod`, `LPC_flow_mod`, `HPC_eff_mod`, `HPC_flow_mod`, `HPT_eff_mod`, `HPT_flow_mod`, `LPT_eff_mod`, `LPT_flow_mod` | Component degradation variables; not used as inputs |
| `Y_dev`, `Y_test` | one unnamed column | RUL target in flight cycles; RUL is constant within each flight cycle and each run reaches zero |

In `DS02-006`, development has 5,263,447 one-hertz samples from official
units `[2, 5, 10, 16, 18, 20]`, covering 446 flight cycles. The official test
split has 1,253,743 samples from units `[11, 14, 15]`, covering 202 cycles.
The selected arrays have no missing or infinite values. The audit checks row
alignment, IDs, run boundaries, cycle order, target consistency, and the local
archive schema before modeling. For memory use, the adapter reads one unit in
chunks and averages `W`, `X_s`, and `X_v` over each flight cycle. This makes the
RUL time unit match the model's cycle rows, but it loses within-flight
variation.

### Run the evaluations

The NASA archive can be downloaded and extracted with these repeatable steps:

```powershell
uv python install 3.14
uv venv .venv --python 3.14
uv pip install --python .venv\Scripts\python.exe -r requirements-nasa-turbofan-ds2.txt
.\.venv\Scripts\python.exe -m scripts.download_nasa_turbofan_ds2
.\.venv\Scripts\python.exe -m scripts.prepare_nasa_turbofan_ds2
.\.venv\Scripts\python.exe -m scripts.audit_nasa_turbofan_ds2
.\.venv\Scripts\python.exe -m scripts.evaluate_multidataset --dataset nasa_turbofan_ds2 --smoke
.\.venv\Scripts\python.exe -m scripts.evaluate_multidataset --dataset nasa_turbofan_ds2
```

Run the other tasks with the same router:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_multidataset --dataset cmapss
.\.venv\Scripts\python.exe -m scripts.evaluate_multidataset --dataset phm2024
```

The smoke run trains on the NASA development units with eight trees and does
not load or score official test units. The full run uses the shared 150-tree
configuration. Generated models and reports are written under
`models/generated/multidataset/` and `reports/generated/multidataset/`, both
Git-ignored. Existing C-MAPSS baseline code and reports are kept separate.

### Shared RUL baseline results

The table reports terminal RUL predictions on official test units. NASA
Simulation-2 has only three test units, so its score is much less stable than
C-MAPSS scores from 100–259 units and should be read as an initial comparison.
These independently trained models share the same architecture and procedure;
this is not a weight-transfer experiment.

| Dataset | Official test units | Terminal RUL RMSE (cycles) | NASA score |
| --- | ---: | ---: | ---: |
| C-MAPSS FD001 | 100 | 28.088 | 6,816.084 |
| C-MAPSS FD002 | 259 | 32.837 | 50,507.798 |
| C-MAPSS FD003 | 100 | 38.331 | 2,082,907.761 |
| C-MAPSS FD004 | 248 | 36.771 | 420,550.125 |
| NASA Simulation-2 DS02-006 mean-only baseline | 3 | 12.634 | 8.235 |

C-MAPSS uses 80/20, 208/52, 80/20, and 199/50 fit/validation units for FD001
through FD004. Official test rows come from separate `test_FD00x.txt` files;
their integer unit IDs are local to those files, so identity is the source file
plus ID. The new evaluation-quality audit found that earlier terminal metrics
omitted six FD002 and eleven FD004 engines with fewer than 30 observed cycles.
They are now included by summarizing their available real readings using the
same fixed-width summary features; no telemetry is fabricated. The table above
reflects the corrected all-engine terminal metrics. These short histories
contain fewer observations than the model's 30-cycle training window. DS02-006's
ablation uses all six development units for its final fit after leave-one-unit-out selection; its
three official test units remain too few for broad generalization claims.

PHM 2024 remains a distinct task. It uses the supplied inputs
`trq_measured`, `oat`, `mgt`, `pa`, `ias`, `np`, and `ng` for separate
`faulty` classification and `trq_margin` regression. Its `id` is used for row
alignment and report metadata only; it is not an engine ID. The experiment
uses 445,597 labeled training rows, 148,542 validation rows, and 148,486 local
held-out rows from the labeled training file. Exact duplicate feature groups
stay together across partitions; the audit found 683,025 groups, 59,600
duplicate rows, and no feature groups or conflicting labels crossing the
partitions. This does not establish engine-disjoint validation. The current
held-out faulty F1 is 0.9954 (prior-only baseline 0.5745); torque-margin RMSE
is 1.0480 (training-mean baseline 14.0326). The official validation and test
files are not loaded and have no fabricated labels. These metrics are not
comparable to RUL scores.

### Evaluation-quality audit and NASA cycle-summary ablation

The audit confirms explicit telemetry-only C-MAPSS/NASA inputs, training-only
feature scaling, unit-grouped validation, and PHM inputs limited to its seven
measurements. NASA predictions use complete current-cycle data, so their time
reference is the end of that flight cycle; no later cycle contributes features.
The NASA ablation uses six-fold leave-one-development-unit-out validation and
selects by mean per-unit RMSE. Mean-only validation RMSE was 8.096 cycles and
the richer summary was 7.954, so the richer summary was selected. It adds
within-cycle standard deviation, minimum, maximum, and slope to each of the 32
existing measurement means. Final rich-summary test RMSE/NASA score were
7.311/101.059 across cycle windows and 10.102/5.161 at terminal cycles. Test
units 11, 14, and 15 had cycle-window RMSEs 4.630, 9.256, and 6.234
respectively. Only the selected feature set was scored on the three official
test units. This preserves more variation inside a completed flight, not more
independent engines.

Repeat the checks and evaluation with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_cmapss_data tests.test_nasa_turbofan_ds2 tests.test_prognostics.NumpyLSTMRULTests -v
.\.venv\Scripts\python.exe -m scripts.evaluate_nasa_cycle_summary_ablation --smoke
.\.venv\Scripts\python.exe -m scripts.evaluate_multidataset --dataset cmapss --report-root reports/generated/evaluation_quality_20261115 --model-root models/generated/evaluation_quality_20261115
.\.venv\Scripts\python.exe -m scripts.evaluate_multidataset --dataset phm2024 --report-root reports/generated/evaluation_quality_20261115 --model-root models/generated/evaluation_quality_20261115
.\.venv\Scripts\python.exe -m scripts.evaluate_nasa_cycle_summary_ablation
.\.venv\Scripts\python.exe -m scripts.audit_multidataset_evaluations
```

New reports, per-unit CSVs, and commands are in the ignored
`reports/generated/evaluation_quality_20261115/` folder. Existing reports and
model artifacts remain untouched.

SECOM is excluded from the router and active benchmark commands because its
semiconductor pass/fail measurements do not support these turbofan tasks. Its
raw files and earlier generated outputs were left untouched. PHM 2024 does not
provide action outcomes, and C-MAPSS and Simulation-2 do not evaluate recovery
actions; no action-effectiveness or physical-safety claim follows from these
results.

### Dataset-aware terminal agent demo

Run the complete terminal presentation for all three datasets:

```powershell
python -m scripts.demo_multidataset_agents --dataset all
```

The default output is a short summary of each example and headline evaluation
metrics. It checks saved predictions against the reports, then shows the metric
highlights and their key limits without printing raw feature tables. Detailed
JSON traces remain under `reports/generated/multidataset_agent_demo/traces/`.
The default evaluation files are in
`reports/generated/evaluation_quality_20261115/`; pass `--evaluation-root PATH`
if they are stored elsewhere.

Use `--verbose` to print raw input previews, architecture stages, full agent
handoffs, detailed example reports, and the complete evaluation tables. The
verbose output also distinguishes the C-MAPSS planner advisory from an
independent safety approval.

To show only the three example results without the saved benchmark summary, use:

```powershell
python -m scripts.demo_multidataset_agents --dataset all --scope sample
```

Use `--scope sample` to show only the walkthrough, or `--scope full` to show
only the complete saved evaluation summary. Scores for RUL, classification,
and torque-margin tasks remain separate and are not combined into one score.

To run only one dataset:

```powershell
python -m scripts.demo_multidataset_agents --dataset cmapss
python -m scripts.demo_multidataset_agents --dataset nasa_turbofan_ds2
python -m scripts.demo_multidataset_agents --dataset phm2024
```

The example is stable by default (C-MAPSS FD001 validation unit at cycle 30,
NASA official development unit 2 at cycle 30, or the lowest PHM labeled
training sample ID). Select another example with `--subset FD004 --unit-id 5
--cycle 40` for C-MAPSS, `--unit-id 10 --cycle 40` for NASA, or `--sample-id
12345` for PHM. A role can be requested explicitly; for example,
`python -m scripts.demo_multidataset_agents --dataset phm2024 --role
recovery_planner` returns `not_supported` with the reason.

For stable examples during a combined sample run, use `--cmapss-unit-id`,
`--cmapss-cycle`, `--nasa-unit-id`, `--nasa-cycle`, and `--phm-sample-id`.
For example, this previews the full observed FD001 validation-engine history
while keeping NASA at its default unit/cycle:

```powershell
python -m scripts.demo_multidataset_agents --dataset all --cmapss-cycle 156
```

| Dataset | Demo roles | Metadata and targets | Advisory route |
|---|---|---|---|
| C-MAPSS FD001–FD004 | Evaluated RUL model → existing Digital Twin prototype → Recovery Planner (unless a narrower `--role` is requested) | Validation unit/cycle metadata; RUL is removed before prediction and shown only afterward | Existing configured planner heuristic; action effects are assumptions and human review is required |
| NASA Turbofan Simulation-2 | Selected rich-summary RUL PrognosticsAgent only | Official development unit and cycle; target is removed before prediction | Twin/Recovery Planner return `not_supported`; no NASA action policy is validated |
| PHM 2024 | Evaluated faulty classifier and torque-margin regressor | `id` stays sample metadata; both targets are absent from each model input | No action policy; Twin, Planner, sequence, and RUL roles return `not_supported` |

Each trace shows metadata, role handoffs, predictions, advisory status, and
then labeled truth for the selected development example. Those single example
comparisons are demonstrations, not new evaluation scores. Prediction
uncertainty from forest tree spread is explicitly marked uncalibrated. The
PHM dataset supplies no asset IDs, so its row-based demo cannot show
unseen-engine generalization. Traces are written to the ignored
`reports/generated/multidataset_agent_demo/traces/` folder.

The ablation saved its selected NASA rich-summary evaluation report but not the
fitted model object. The first demo run therefore reproduces the same final fit
on the six official development units and caches that model under the ignored
`models/generated/multidataset_agent_demo/` folder; it does not open NASA test
units. The C-MAPSS Twin transition artifact is similarly created only if
missing, using the existing demo's fit-unit-only training step. Neither
artifact changes the saved evaluation reports or raw data. The Twin/Planner
remain a research prototype: simulated action effects do not establish
real-world effectiveness or physical safety.
