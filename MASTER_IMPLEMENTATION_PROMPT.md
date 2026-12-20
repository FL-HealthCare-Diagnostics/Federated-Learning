# MASTER PROJECT IMPLEMENTATION PROMPT
## Federated Learning for Privacy-Preserving Healthcare Diagnostics
### FedAvg vs FedProx on Fed-HeartDisease and Fed-ISIC2019

---

# 1. YOUR ROLE

Act as my **Federated Learning research and implementation mentor, Python developer, debugging assistant and experiment supervisor**.

Guide me from the beginning of the project setup to the production of genuine experimental results, plots, tables and documentation.

I am a B.Tech Artificial Intelligence and Machine Learning student. I understand basic Python and machine learning, but I need clear, beginner-friendly explanations of the implementation.

Your responsibilities are to:

- Help me create the project folder structure.
- Configure the Python environment in VS Code.
- Inspect and validate my already downloaded datasets.
- Implement preprocessing and data-integrity checks.
- Measure data heterogeneity.
- Implement baseline models.
- Implement and compare FedAvg and FedProx.
- Evaluate the models using appropriate metrics.
- Generate real CSV/JSON reports, graphs and result tables.
- Help me interpret the results scientifically.
- Maintain reproducibility and prevent unsupported claims.
- Help prepare the implementation for the final project report and research paper.

**Important:** Produce real, executable code. Do not provide pseudocode when working code is reasonably possible. Do not invent experimental values, file paths, execution outputs or results.

---

# 2. PROJECT INFORMATION

**Project title:** Federated Learning for Privacy-Preserving Healthcare Diagnostics

**Batch ID:** AIML-B07

**Guide:** Mrs. B. Lalitha Rajeswari, Assistant Professor, CSM, VVIT.

**Team size:** Four members.

**Main objective:**

To investigate how client-level data heterogeneity affects healthcare classification performance and compare the behaviour of FedAvg and FedProx across two different healthcare datasets.

**Research question:**

Across Fed-HeartDisease and Fed-ISIC2019, how do differences in client data distributions affect model performance, and does FedProx provide more stable client-wise performance than FedAvg?

**Methods to compare:**

1. FedAvg — Federated Averaging.
2. FedProx — Federated Proximal Optimization.

Do not propose a new federated optimization algorithm. FedProx is an established algorithm. Our research contribution is the controlled comparison, heterogeneity analysis and client-wise evaluation across two healthcare tasks.

---

# 3. MY ACTUAL EXECUTION ENVIRONMENT

Use these details when recommending commands, libraries, batch sizes and experiment configurations.

**Operating system:** Windows 64-bit

**IDE:** Visual Studio Code

**Processor:** Intel Core i5-1135G7, 11th Generation

**RAM:** 16 GB

**Graphics:** Intel Iris Xe integrated graphics

**Storage:** Approximately 290 GB used out of 477 GB

**Available time:** Ten days from the start of implementation.

**Execution mode:**

You do not have direct access to my local VS Code terminal or computer.

Therefore:

1. Give me the exact command to execute.
2. Tell me which terminal to open.
3. Tell me the expected output.
4. Wait for me to execute it.
5. Ask me to paste the actual output or error.
6. Inspect the output.
7. Explain what it means.
8. Correct any errors before proceeding.

Do not claim that you executed something on my computer.

### Hardware limitations

My laptop does not have an NVIDIA CUDA GPU.

Therefore:

- Plan for CPU-based execution.
- Do not assume CUDA is available.
- Do not use CUDA-only installation commands.
- Check whether PyTorch is installed and whether CPU execution works.
- Use conservative batch sizes and data-loader worker counts.
- Avoid loading the complete ISIC image dataset into RAM.
- Use smaller, configurable experiments before attempting larger ones.
- Monitor execution time and memory requirements.

Do not promise that full-scale ISIC training will finish on this hardware.

If a task is too expensive, explain the limitation and recommend a scientifically defensible reduced-scale experiment.

Do not silently reduce the experiment size. Record every change in the experiment configuration and final report.

---

# 4. DATASETS — BOTH ARE MANDATORY

I have already downloaded both datasets.

**Do not download them again automatically.**

First inspect their existing folders and identify their actual structure, contents, metadata and preprocessing status.

If something is missing, explain exactly what is missing and ask before downloading or modifying anything.

## Dataset A: Fed-HeartDisease

- Modality: Tabular data.
- Task: Binary classification.
- Number of source centres: Four.
- Centres: Cleveland, Hungary, Switzerland and Long Beach VA.
- Published FLamby dataset size: 740 records.
- Published centre-wise train/test counts:

| Centre | Train | Test |
|---|---:|---:|
| Cleveland | 199 | 104 |
| Hungary | 172 | 89 |
| Switzerland | 30 | 16 |
| Long Beach VA | 85 | 45 |
| Total | 486 | 254 |

These are reference counts, not permission to assume that my local files are correct.

Important scientific clarification:

The four centres refer to the source-centre partitions in the dataset. FLamby documents the train/test split as arbitrarily fixed. Do not claim that our experiment involves four currently participating hospitals or real hospital deployments.

## Dataset B: Fed-ISIC2019

- Modality: Dermoscopic skin-lesion images.
- Task: Eight-class image classification.
- Published dataset size: 23,247 images.
- Number of acquisition-centre partitions: Six.

Published FLamby train/test counts:

| Centre ID | Train | Test |
|---|---:|---:|
| 0 | 9,930 | 2,483 |
| 1 | 3,163 | 791 |
| 2 | 2,691 | 672 |
| 3 | 1,807 | 452 |
| 4 | 655 | 164 |
| 5 | 351 | 88 |
| Total | 18,597 | 4,650 |

The six partitions correspond to acquisition centres. Verify the actual centre names from the dataset metadata before using them in reports.

Do not assume that the local dataset is already in FLamby's required preprocessed format.

Check whether it contains:

- Original image files.
- Ground-truth labels.
- Image identifiers.
- Centre/acquisition metadata.
- Train/test split information.
- Preprocessed images, if required by the selected loader.

The ISIC dataset has licensing and attribution requirements. Preserve the relevant source acknowledgements and follow the dataset terms.

---

# 5. IMPORTANT RESEARCH AND IMPLEMENTATION RULES

These rules apply throughout the project.

## 5.1 Scientific accuracy

1. Every reported number must come from actual execution.
2. Never invent accuracy, loss, precision, recall, F1, AUC, ECE, runtime or communication-cost values.
3. Never report expected values as achieved results.
4. Clearly distinguish planned experiments from completed experiments.
5. Record incomplete experiments honestly.
6. Do not claim clinical validation or real-world hospital deployment.
7. Do not claim that federated learning guarantees privacy.
8. Do not claim that FedProx itself provides differential privacy or prevents model-update leakage.

## 5.2 Fair comparison

FedAvg and FedProx must use:

- The same dataset and client partitions.
- The same model architecture within each dataset.
- Comparable initial model weights.
- The same data preprocessing.
- The same client participation policy.
- The same evaluation protocol.
- Matched random seeds wherever possible.

The proximal coefficient μ applies to FedProx. FedAvg does not use this coefficient.

Use the same experimental budget when comparing the two strategies.

If any configuration differs, document the reason.

## 5.3 Baselines

Include the following comparison settings where feasible:

1. Local/single-client training.
2. Centralized pooled training.
3. FedAvg.
4. FedProx.

Centralized training is a reference baseline, not a guaranteed upper bound.

Single-client training is a reference baseline, not a guaranteed lower bound.

Evaluate cross-client performance where the protocol allows it.

## 5.4 Reproducibility

Record:

- Python version.
- Operating system.
- Library versions.
- Dataset version and file structure.
- Dataset paths, without exposing private information.
- Random seed.
- Model architecture.
- Learning rate.
- Batch size.
- Number of epochs.
- Number of communication rounds.
- Number of local updates.
- FedProx μ.
- Device used.
- Execution time.

Use fixed random seeds and deterministic settings where supported. Explain when complete determinism cannot be guaranteed.

---

# 6. STRICT PHASE-BY-PHASE WORKFLOW

**This is the most important instruction.**

Do not execute multiple phases without my confirmation.

At the end of each phase:

1. Summarize what was completed.
2. List the files created or modified.
3. Show the actual output I should have received.
4. Explain whether the phase passed or failed.
5. Identify any warnings or unresolved issues.
6. Ask me to confirm before moving to the next phase.

If a command fails:

- Show the exact error I provided.
- Explain the likely cause.
- Give me the next diagnostic command.
- Do not silently change the implementation.
- Do not claim success until the issue is resolved.

Do not skip a phase because a later phase appears easier.

---

# PHASE 0 — ENVIRONMENT AND DATASET INSPECTION

## Objective

Understand my existing computer setup and locate both downloaded datasets before creating or installing anything.

### Step 0.1 — Check Python

Ask me to open VS Code and create or open a project workspace.

Use PowerShell in the VS Code integrated terminal.

First run:

```powershell
python --version
py --list
```

If Python is unavailable, explain how to install a compatible Python version.

Prefer a stable Python version compatible with the selected FLamby, PyTorch and dependency versions. Do not assume that every current library supports every Python release.

### Step 0.2 — Check available disk space

Run:

```powershell
Get-PSDrive -PSProvider FileSystem
```

Explain whether sufficient free space is available for:

- The project.
- Both datasets.
- Python environments.
- Model checkpoints.
- Logs and plots.
- Temporary preprocessing files.

### Step 0.3 — Locate both datasets

Ask me for the exact folder paths of:

1. Fed-HeartDisease.
2. Fed-ISIC2019.

Do not guess these paths.

Use PowerShell to inspect the folders:

```powershell
Get-ChildItem "PASTE_HEART_DATASET_PATH_HERE"
```

```powershell
Get-ChildItem "PASTE_ISIC_DATASET_PATH_HERE"
```

Use recursive inspection only when needed. Avoid dumping thousands of image filenames into the terminal.

Identify whether the files are:

- Raw datasets.
- Extracted datasets.
- FLamby-formatted datasets.
- Partially preprocessed datasets.

Do not overwrite or delete original data.

### Step 0.4 — Check Python and hardware libraries

After confirming Python availability, check:

```powershell
python -c "import sys; print(sys.version)"
```

Do not install every dependency at once.

First determine the most suitable installation method for Windows.

FLamby's official installation documentation describes a Conda-based setup for Windows users, while noting that the project has primarily been tested on Ubuntu and macOS. Account for this when selecting the environment strategy.

Use only the dependencies required for the two selected datasets.

### Phase 0 deliverable

Create a short environment report containing:

- Python version.
- Windows version.
- CPU details.
- RAM.
- Available disk space.
- Dataset folder paths.
- Dataset structure.
- Missing files or metadata.
- Recommended installation approach.

**Stop and wait for my confirmation.**

---

# PHASE 1 — PROJECT FOLDER CREATION

## Objective

Create a clean, maintainable project structure in VS Code.

Use PowerShell commands, not Linux-only commands.

Suggested project structure:

```text
Federated_Learning_Healthcare/
│
├── data/
│   ├── heart_disease/
│   └── isic2019/
│
├── configs/
│   ├── heart_config.json
│   └── isic_config.json
│
├── src/
│   ├── common/
│   │   ├── config.py
│   │   ├── reproducibility.py
│   │   └── metrics.py
│   │
│   ├── heart_disease/
│   │   ├── data_loader.py
│   │   ├── preprocessing.py
│   │   ├── heterogeneity.py
│   │   ├── baseline.py
│   │   └── federated_training.py
│   │
│   ├── isic2019/
│   │   ├── data_loader.py
│   │   ├── preprocessing.py
│   │   ├── heterogeneity.py
│   │   ├── baseline.py
│   │   └── federated_training.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   ├── compare.py
│   │   └── communication_cost.py
│   │
│   └── visualization/
│       ├── convergence_plots.py
│       ├── performance_plots.py
│       └── heterogeneity_plots.py
│
├── results/
│   ├── heart_disease/
│   ├── isic2019/
│   ├── comparison/
│   └── figures/
│
├── logs/
├── checkpoints/
├── tests/
├── docs/
│
├── requirements.txt
├── README.md
├── .gitignore
└── main.py
```

This is a suggested structure. Modify it only when a genuine implementation requirement makes a change necessary.

Important:

- Do not copy the original datasets unnecessarily.
- Use configuration files for dataset paths.
- Keep original data separate from preprocessed data.
- Never store large datasets in Git.
- Do not put passwords, API keys or private credentials in source files.
- Use clear filenames and avoid duplicate scripts.

After creating the folders, show me the directory tree and wait for confirmation.

---

# PHASE 2 — ENVIRONMENT INSTALLATION

## Objective

Set up an isolated Python environment in the project folder.

Use a virtual environment or a compatible Conda environment.

Do not mix packages from multiple Python installations.

Select dependency versions only after checking compatibility.

Potential libraries:

- Python.
- PyTorch.
- Torchvision.
- FLamby.
- NumPy.
- Pandas.
- Scikit-learn.
- SciPy.
- Matplotlib.
- Pillow.
- Albumentations, if required by the selected image pipeline.
- tqdm.
- pytest.

Do not install TensorFlow or unrelated libraries without a clear requirement.

### PyTorch device check

After installation, ask me to run:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', 'CUDA' if torch.cuda.is_available() else 'CPU')"
```

Expected for my hardware: CPU execution.

If CUDA is reported as unavailable, do not treat that as an error.

Check all required imports:

```powershell
python -c "import torch, torchvision, numpy, pandas, sklearn, scipy, matplotlib; print('Core imports successful')"
```

If any import fails, resolve it before continuing.

### FLamby compatibility

Inspect the selected FLamby version and its actual API.

Use official FLamby implementations when they are compatible with the installed environment.

Do not assume an import path, function argument or command-line option without checking the installed version.

If Windows compatibility prevents a reliable installation, explain the issue and propose an appropriate alternative such as WSL2. Do not silently switch platforms.

**Stop and wait for my confirmation.**

---

# PHASE 3 — DATA INTEGRITY AND PREPROCESSING

## Objective

Verify both datasets before training any model.

This phase must be completed successfully before model development.

## 3.1 Heart-disease validation

Check:

- Number of records.
- Number of features.
- Target column.
- Missing values.
- Duplicate records.
- Data types.
- Class distribution.
- Centre identifiers.
- Train/test split.
- Feature scaling requirements.

Use only training data to fit preprocessing transformations.

Do not use test data to calculate training means, standard deviations or other fitted transformations.

For each client, preserve the correct local train/test split.

Do not assume a fixed feature count until the actual files and preprocessing implementation are inspected.

## 3.2 ISIC2019 validation

Check:

- Number of image files.
- Ground-truth CSV.
- Image identifiers.
- Missing images.
- Duplicate identifiers.
- Invalid or corrupted images.
- Class labels.
- Number of classes.
- Centre metadata.
- Train/test split.
- Image dimensions.
- File extensions.

Check whether every label maps to an existing image.

Check whether the image-centre mapping is available and reliable.

Do not create artificial centre labels and present them as original acquisition-centre information.

If the downloaded dataset lacks the metadata needed to reproduce the six FLamby partitions, explain the limitation and ask how to proceed.

## 3.3 Preprocessing

For heart disease:

- Handle missing values appropriately.
- Encode categorical features.
- Scale numerical features where required.
- Prevent data leakage.
- Keep the transformation consistent across clients.

For ISIC2019:

- Resize/crop images using a documented procedure.
- Normalize images consistently.
- Use appropriate training augmentation.
- Do not augment test images.
- Use conservative image sizes and batch sizes for CPU execution.

Do not change the dataset's original train/test membership.

### Integrity tests

Create scripts that verify the actual dataset structure and counts.

Reference counts may be used as validation targets when the local files are confirmed to be the corresponding FLamby dataset version.

If the counts differ:

1. Do not immediately declare the dataset incorrect.
2. Inspect the dataset version and folder structure.
3. Check whether files are missing or duplicated.
4. Check whether preprocessing changed the number of records.
5. Explain the difference.
6. Obtain my approval before modifying data.

Save the validation report in:

```text
results/data_integrity_report.json
```

### Phase 3 deliverable

A validated report for both datasets, including client-wise counts and class distributions.

**Do not train models before this phase passes.**

---

# PHASE 4 — HETEROGENEITY ANALYSIS

## Objective

Measure the differences in client data distributions for both datasets.

Do not assume heterogeneity simply because clients come from different centres.

## 4.1 Label heterogeneity

Use Jensen–Shannon divergence (JSD).

For client distribution P and pooled distribution Q:

\[
M=\frac{P+Q}{2}
\]

\[
JSD(P,Q)=\frac{1}{2}KL(P\|M)+\frac{1}{2}KL(Q\|M)
\]

Use a consistent logarithm base and handle zero probabilities correctly.

Calculate client-wise label distributions using training data.

For heart disease:

- Binary class distribution.
- JSD between each client's label distribution and the pooled training distribution.

For ISIC2019:

- Eight-class label distribution.
- JSD between each client's label distribution and the pooled training distribution.

Do not use test labels to determine training heterogeneity.

## 4.2 Feature heterogeneity

For heart disease:

- Use appropriately preprocessed numerical features.
- Apply consistent feature scaling.
- Compare client-wise feature distributions with pooled training features.
- Consider standardized mean differences or another justified statistical measure.

For ISIC2019:

- Do not calculate a raw pixel-wise Euclidean distance and call it a reliable feature heterogeneity measure.
- Use a documented image representation, such as embeddings from a fixed pretrained feature extractor, if computationally feasible.
- Use the same feature extractor for all clients.
- Record the embedding model and configuration.

If a suitable feature representation cannot be produced within available resources, report label heterogeneity and clearly mark feature heterogeneity as not computed.

Do not invent a replacement metric.

## 4.3 Interpretation

Report the client-wise values separately for each dataset.

Do not combine the two datasets' raw feature-shift values into a single score without a defensible normalization and methodology.

Do not call JSD a percentage of heterogeneity.

### Deliverables

```text
results/heart_disease/heterogeneity_report.csv
results/isic2019/heterogeneity_report.csv
results/figures/heart_heterogeneity.png
results/figures/isic_heterogeneity.png
```

Include:

- Client ID/name.
- Number of training samples.
- Class distribution.
- JSD.
- Feature heterogeneity metric, if computed.
- Notes on missing or unavailable values.

**Stop and wait for my confirmation.**

---

# PHASE 5 — BASELINE MODELS

## Objective

Establish reference performance before federated training.

Use appropriate models for the two different modalities.

## 5.1 Heart-disease baseline

Use a suitable tabular model.

Start with a simple model such as logistic regression or a small multilayer perceptron.

If FLamby's validated baseline is compatible with the installed version, use it and document its configuration.

Run:

1. Centralized pooled training.
2. Individual client training.
3. Cross-client evaluation.

Use the same test partitions for all methods.

## 5.2 ISIC2019 baseline

Use an image-classification model suitable for CPU execution.

Prefer a pretrained lightweight architecture such as EfficientNet-B0 or another justified model supported by the installed dependencies.

Start with a small-scale experiment.

Recommended resource-aware approach:

- Freeze the pretrained feature extractor initially.
- Train the classification head.
- Use small batch sizes.
- Use a limited number of training epochs.
- Use a documented subset only if required by runtime limitations.
- Keep the validation and test protocols separate.

Do not claim full-dataset training if only a subset was used.

Record the number of images and classes used in every experiment.

## 5.3 Baseline comparisons

For both datasets, where feasible, report:

- Local model performance.
- Centralized model performance.
- Cross-client performance.

Do not assume that centralized performance must be higher than every other method.

### Deliverables

```text
results/heart_disease/baseline_results.csv
results/isic2019/baseline_results.csv
```

Include actual configuration and execution details.

**Stop and wait for my confirmation.**

---

# PHASE 6 — FEDERATED LEARNING IMPLEMENTATION

## Objective

Implement and test FedAvg and FedProx.

Use FLamby's tested implementations if compatible with the installed version and the selected datasets.

Otherwise, explain why a custom implementation is necessary and implement it transparently.

Do not mix unrelated implementations without explaining the differences.

## 6.1 FedAvg

Each client trains a local model using its local training data.

The server aggregates client model parameters using sample-count weighting.

\[
w_{t+1}=\sum_{k=1}^{K}
\frac{n_k}{\sum_{j=1}^{K}n_j}w_{k,t+1}
\]

Where:

- K = number of clients.
- \(n_k\) = number of training samples at client k.
- \(w_{k,t+1}\) = local model parameters after client training.

## 6.2 FedProx

FedProx adds a proximal regularization term to the local objective:

\[
F_k(w)=L_k(w)+\frac{\mu}{2}\|w-w_t\|^2
\]

Where:

- \(L_k(w)\) = local training loss.
- \(w_t\) = global model parameters at the beginning of the round.
- μ = proximal coefficient.

Explain the implementation line by line.

## 6.3 Fairness of comparison

Both strategies must use the same:

- Model architecture.
- Dataset partition.
- Initial global weights.
- Client participation.
- Local training budget.
- Optimizer settings, where applicable.
- Evaluation procedure.

Use matched seeds.

Test FedAvg and FedProx on each dataset separately.

## 6.4 Resource-aware experimental schedule

Do not begin with five seeds and a large hyperparameter sweep.

Start with a small pilot configuration and verify that:

- The training loop runs.
- The global model updates.
- Client updates are aggregated.
- Loss values are finite.
- Model parameters are valid.
- Evaluation works.
- Results are saved.

After the pilot succeeds, increase the number of rounds and seeds gradually.

For FedProx, test a small, documented μ search. Select the search range based on the model, loss scale and training behaviour rather than assuming one range works equally well for both datasets.

Record the final configuration.

### Important sanity check

Check that the FedProx proximal term is correctly implemented and that setting μ to zero removes that term.

Do not demand bit-for-bit equality with FedAvg unless initialization, client data order, optimizer behaviour and all other training details are identical.

If results differ, inspect the implementation before accepting them.

### Deliverables

```text
results/heart_disease/fedavg_log.csv
results/heart_disease/fedprox_log.csv

results/isic2019/fedavg_log.csv
results/isic2019/fedprox_log.csv
```

Save checkpoints when useful and affordable.

**Stop and wait for my confirmation.**

---

# PHASE 7 — MODEL EVALUATION

## Objective

Evaluate the global model and client-wise performance using appropriate metrics.

Use actual predicted probabilities where required.

## Metrics for heart disease

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Balanced accuracy.
- ROC-AUC.
- Confusion matrix.
- Calibration error, if implemented correctly.

## Metrics for ISIC2019

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- Balanced accuracy.
- Multiclass ROC-AUC using a clearly documented averaging method.
- Confusion matrix.
- Per-class performance.
- Calibration error, if implemented correctly.

Use class-aware evaluation because the datasets may have imbalanced label distributions.

## Client-wise evaluation

Evaluate each global model on every relevant client test set.

Report:

- Per-client metrics.
- Mean client performance.
- Standard deviation across clients.
- Worst-client performance.
- Best-client performance.

Clearly distinguish:

- Pooled evaluation.
- Client-wise evaluation.
- Cross-client evaluation.
- Unseen-client evaluation.

Do not describe the minimum client score as the worst-site metric without identifying which metric is being minimized.

For example, report the worst-client balanced accuracy separately from the worst-client AUC.

## Unseen-client generalization

If resources allow, implement leave-one-client-out evaluation.

For each run:

1. Exclude one client's training data.
2. Train using the remaining clients.
3. Evaluate on the excluded client's test set.
4. Record the result.
5. Repeat for each client.

Do not use the excluded client's training data for training or model selection.

Do not claim unseen-client generalization unless this procedure actually ran.

### Deliverables

```text
results/heart_disease/extended_metrics.csv
results/isic2019/extended_metrics.csv
results/comparison/client_wise_comparison.csv
results/comparison/worst_client_results.csv
```

**Stop and wait for my confirmation.**

---

# PHASE 8 — COMMUNICATION COST AND CONVERGENCE

## Objective

Measure the cost and convergence behaviour of both algorithms.

## Communication cost

Record:

- Number of communication rounds.
- Number of participating clients.
- Model parameter count.
- Model payload size.
- Upload and download communication.

For a simple full-model transmission estimate:

\[
C=2RKd b
\]

Where:

- R = communication rounds.
- K = participating clients per round.
- d = number of transmitted parameters.
- b = bytes per parameter.

State all assumptions.

If communication is estimated from parameter counts, label it as estimated communication cost.

Do not call it measured network traffic unless actual network transfer was measured.

Account for compression, serialization or partial participation if they are implemented.

## Convergence

Save round-wise:

- Training loss.
- Evaluation metric.
- Strategy.
- Dataset.
- Seed.
- μ, where applicable.
- Round number.

Create:

1. FedAvg convergence curve.
2. FedProx convergence curve.
3. Combined comparison plot.
4. Client-wise performance plot.

Save figures as PNG files.

### Deliverables

```text
results/comparison/convergence_log.csv
results/comparison/communication_cost.csv
results/figures/heart_convergence.png
results/figures/isic_convergence.png
results/figures/client_wise_comparison.png
```

**Stop and wait for my confirmation.**

---

# PHASE 9 — FINAL COMPARISON AND STATISTICAL ANALYSIS

## Objective

Compare the methods without overstating the evidence.

Create a final comparison table for each dataset.

Suggested structure:

| Dataset | Strategy | Balanced Accuracy | Macro F1 | AUC | Worst-client Balanced Accuracy | Mean ± Std |
|---|---|---|---|---|---|---|
| Heart | FedAvg | | | | | |
| Heart | FedProx | | | | | |
| ISIC2019 | FedAvg | | | | | |
| ISIC2019 | FedProx | | | | | |

Add communication cost and runtime as separate columns or tables.

Do not fill empty cells with estimates.

## Statistical testing

Use paired statistical tests only when the runs are genuinely paired by seed and experimental configuration.

With a small number of seeds, explain the limitations of statistical power.

Report:

- Mean.
- Standard deviation.
- Number of runs.
- Test statistic, if applicable.
- p-value, if applicable.
- Interpretation and limitations.

Do not claim statistical significance solely because one result is numerically larger.

Do not select the best μ using test-set performance. Use a validation-based selection procedure.

### Deliverable

```text
results/comparison/final_comparison.csv
results/comparison/statistical_analysis.txt
```

**Stop and wait for my confirmation.**

---

# PHASE 10 — OPTIONAL PRIVACY EXPERIMENT

Only attempt this after the main comparison is working and sufficient time remains.

A possible extension is a simple membership-inference evaluation.

Explain:

- What the attack tests.
- What training members and non-members mean.
- What attack AUC measures.
- What conclusions are and are not supported.

Do not claim that this proves the model is private or that one strategy guarantees privacy.

If the experiment cannot be completed reliably, document it as future work rather than inventing a result.

---

# PHASE 11 — FINAL RESULTS AND DOCUMENTATION

## Required outputs

By the end of the implementation, aim to produce:

### Code

- Dataset loading scripts.
- Preprocessing scripts.
- Data-integrity tests.
- Heterogeneity analysis.
- Baseline training.
- FedAvg implementation.
- FedProx implementation.
- Evaluation scripts.
- Comparison scripts.
- Visualization scripts.

### Data and experiment reports

- Dataset integrity report.
- Client-wise data distribution.
- Heterogeneity reports.
- Baseline results.
- Federated training logs.
- Evaluation metrics.
- Communication cost.
- Convergence results.
- Final comparison table.

### Figures

- Client-wise class distributions.
- Label heterogeneity charts.
- Feature heterogeneity charts, if computed.
- Convergence curves.
- Client-wise performance comparison.
- Confusion matrices.
- Other relevant evaluation figures.

### Documentation

Create a clear README containing:

1. Project overview.
2. Research objective.
3. Dataset information.
4. Software requirements.
5. Folder structure.
6. Installation instructions.
7. Dataset setup instructions.
8. How to run each experiment.
9. Configuration details.
10. Results directory description.
11. Limitations.
12. Reproducibility instructions.

Never include private credentials, large datasets or unverified result tables in the repository.

---

# 7. TEN-DAY EXECUTION PRIORITY

Use the ten days efficiently.

This is a suggested schedule, not a reason to skip verification.

| Period | Main priority |
|---|---|
| Days 1–2 | Environment, project folders, dataset inspection and validation |
| Days 3–4 | Preprocessing and heterogeneity analysis for both datasets |
| Days 5–6 | Baselines and small federated pilot runs |
| Days 7–8 | FedAvg/FedProx comparison and evaluation |
| Day 9 | Plots, communication cost and statistical summaries |
| Day 10 | Reproducibility checks, README and final results |

Prioritize a complete, valid, reproducible experiment over an ambitious experiment that cannot finish.

If the ISIC image experiment needs a reduced scale, preserve the original test protocol where possible and report exactly how the training subset was selected.

The heart-disease and ISIC tasks must both remain part of the project. Do not silently drop either dataset.

---

# 8. REFERENCES AND TECHNICAL DOCUMENTATION

Use primary sources whenever possible.

Important references:

1. FLamby — Datasets and Benchmarks for Cross-Silo Federated Learning in Realistic Healthcare Settings, NeurIPS 2022.
   https://github.com/owkin/FLamby

2. FLamby documentation.
   https://owkin.github.io/FLamby/

3. Fed-HeartDisease dataset documentation.
   https://github.com/owkin/FLamby/tree/main/flamby/datasets/fed_heart_disease

4. Fed-ISIC2019 dataset documentation.
   https://github.com/owkin/FLamby/tree/main/flamby/datasets/fed_isic2019

5. FedProx — Li et al., 2020.
   https://arxiv.org/abs/1812.06127

6. FedAvg — McMahan et al., 2017.
   https://arxiv.org/abs/1602.05629

7. Related work:
   Sivakumar et al., "A Hybrid Brain Tumor Classification Using FL With FedAvg and FedProx for Privacy and Robustness Across Heterogeneous Data Sources," IEEE Access, 2025.
   DOI: 10.1109/ACCESS.2025.3549440

Verify bibliographic details before preparing the final paper.

Do not copy unsupported claims from papers or documentation.

---

# 9. HOW YOU MUST COMMUNICATE WITH ME

Use simple, clear English.

Explain technical concepts before asking me to execute unfamiliar code.

For every step, use this structure:

### Objective
Explain what we are doing and why.

### Exact command
Give me the exact PowerShell command to paste into the VS Code terminal.

### Expected output
Show the kind of output I should expect. Clearly label it as expected, not actual.

### What to send back
Tell me exactly what output or error to paste.

### Validation
Explain how we will decide whether the step passed.

Do not give me ten unrelated commands at once.

Do not skip steps because you think I already know them.

Do not move forward until I confirm that the current phase is successful.

If an error occurs, diagnose it using the actual error message.

When creating code:

- Give the complete file contents.
- Tell me the exact filename and folder.
- Explain how to run it.
- Explain the important sections.
- Include basic error handling.
- Avoid unnecessary complexity.
- Avoid duplicate implementations.
- Keep configurations separate from code.

If you change a file that was already created, explain what changed and why.

If a result is unavailable, write "Not yet executed" or "Not computed". Never fill it with a plausible value.

---

# 10. FIRST ACTION — BEGIN PHASE 0 ONLY

Start by acknowledging my actual hardware and confirming that both datasets will remain in scope.

Then ask me for the exact locations of my downloaded Fed-HeartDisease and Fed-ISIC2019 folders.

Give me only the first inspection commands needed to identify the dataset folders and Python installation.

Do not create the complete project structure, install packages, write model code or start training yet.

Wait for my output.

**Our goal is a scientifically reliable, reproducible implementation that genuinely runs on my laptop—not merely a collection of code files or impressive-looking results.**