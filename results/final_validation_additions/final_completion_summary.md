# Phase 3 completion summary

Date: 2026-12-20. Profile of every audited result: **full**.

## Safety and integrity

- **No existing file was modified, renamed, moved or deleted.**
  - `git status` after this phase shows only the new folder `results/final_validation_additions/`.
  - It also shows four `*_record.json` timestamp changes and the untracked `.vscode/` and `results/ALL_RESULTS.txt`.
    Those predate this phase and were not touched.
- **No training and no change to the pipeline.** No model was trained, retrained or fine-tuned. No hyperparameter, μ,
  config, checkpoint, dataset or five-seed result changed.
- **Where every new number comes from:**
  - a script in `scripts/`, run on existing run records, checkpoints, saved predictions, configs or FLamby's shipped
    benchmark CSVs;
  - or a verbatim quotation from a paper.
- **Outside the project:** `pypdf`, used to read the reference PDFs, was installed into a temporary scratch folder, not
  into `.venv`.

## Files created

| File | Purpose |
|---|---|
| `final_experiment_audit.md` | Inventory, requirement table, findings F1–F7, comparison with FLamby |
| `fedprox_heart_validation.md` | Heart FedProx = FedAvg investigation |
| `ece_statistical_revalidation.md` | Heart ECE paired test: original vs recalculated |
| `communication_cost_analysis.md` | Items A–H, upload/download, all analyses, theoretical |
| `reproducibility_audit.md` | 13 checks with evidence |
| `literature_comparison.csv` | 15 rows: FLamby benchmark (6), FedAvg/FedProx sources, team reference papers |
| `final_completion_summary.md` | This file |
| `flamby_benchmark_comparison.csv` (+ `.provenance.json`) | 46 rows comparing this project with FLamby's own benchmark, per test set |
| `fedprox_heart_checkpoint_comparison.csv`, `fedprox_heart_validation_checks.json` | Weight, probability and prediction comparison; gradient check |
| `ece_heart_paired_values.csv`, `ece_heart_revalidation.json` | Five paired ECE values (17 digits) and recalculated statistics |
| `communication_cost_detailed.csv`, `model_payload_facts.json` | Per-analysis communication totals; parameter, dtype and byte facts |
| `run_record_audit.csv`, `run_record_audit_summary.json` | Per-record audit of all 566 run records |
| `scripts/*.py` (5) | The read-only scripts that produced every file above |

**Regenerate with** (from the repo root):

```
.\.venv\Scripts\python.exe -I results\final_validation_additions\scripts\communication_and_run_audit.py . results\final_validation_additions
.\.venv\Scripts\python.exe -I results\final_validation_additions\scripts\heart_fedprox_validation.py . results\final_validation_additions
.\.venv\Scripts\python.exe -I results\final_validation_additions\scripts\ece_revalidation.py . results\final_validation_additions
.\.venv\Scripts\python.exe -I results\final_validation_additions\scripts\flamby_benchmark_comparison.py . results\final_validation_additions\flamby_benchmark_comparison.csv
.\.venv\Scripts\python.exe -I results\final_validation_additions\scripts\literature_comparison.py results\final_validation_additions
```

## Outcome

- **No defects in code or results were found.** The two questionable results are explained:
  - Heart FedProx = FedAvg is genuine, and FLamby's own benchmark shows the same;
  - the Heart ECE statistics are correct and only displayed at too low a precision.
- **One undocumented methodological deviation (F3):** the Heart pooled baseline uses per-client standardisation, while
  FLamby's pooled mode uses pooled statistics.
- **Minor metadata issues:** the thread-count record (F4) and incomplete sensitivity-record fields (F6).

## Follow-up done after approval (2026-12-20)

- **Documentation wording applied:**
  - `FINAL_PROJECT_REPORT.md` §6 Heart: the FedAvg vs FedProx / ECE sentence;
  - `docs/methodology.md`: pooled standardisation deviation, thread-count artefact, sensitivity-record fields;
  - `docs/flamby_modifications.md`: a protocol-differences section.
- **Supplementary Heart pooled run** with FLamby's pooled normalisation: `supplementary_heart_pooled_flamby_norm/`. It
  reproduces FLamby's pooled result.
- **Not changed:** `src/evaluation/compare.py` formatting and note text, and the generated `statistical_analysis.txt`,
  `docs/results_tables.md` and `results/ALL_RESULTS.txt`. These would need code changes and regeneration.

## Original approval list (as written before approval)

1. **Documentation wording (F2, F3, F4, F6):**
   - `FINAL_PROJECT_REPORT.md` §6 Heart: the ECE sentence;
   - `docs/methodology.md`: pooled standardisation and the thread-count note;
   - `docs/flamby_modifications.md`: the pooled standardisation;
   - optionally the note text and number formatting in `src/evaluation/compare.py`.
2. **Optional supplementary run (F3):** a Heart pooled baseline with FLamby's pooled normalisation. It takes 5 seeds
   and a few CPU minutes, writes new files only and does not replace the existing baseline. This is training, so it
   needs approval.
3. **Frontend development.**
