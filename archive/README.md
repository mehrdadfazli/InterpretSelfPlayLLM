# Archive: superseded Stage 1 code

Not used by the final qwen-boxed pipeline. Kept for provenance: these produced the azr_boxed and v2-regrade
results that `reports/stage1_summary.md` still describes. Their outputs are not in git; they are in the
OneDrive bundle (`azr_boxed_superseded`). The files are kept as they were, except that imports of the v2
extractor now read `from extract_v2 import ...`, so put `archive/src` on `PYTHONPATH` to run them.

| file | what it was | why it was dropped |
|---|---|---|
| `src/extract_v2.py` | v2 answer extractor that tolerates sentences inside `<answer>` blocks | Built for the azr_boxed outputs. The final pipeline grades with the vendored Qwen harness (`src/stage1/harness.py`) instead. |
| `tests/test_extract_v2.py` | Unit tests for the v2 extractor | Goes with `extract_v2.py`. |
| `scripts/regrade_v2.py` | CPU re-grade of saved outputs with v2 (writes `grades_v2.jsonl` sidecars) | v2 superseded by the harness grader. |
| `scripts/regrade_report.py` | v1-vs-v2 flip tables, `reports/regrade_audit.md`, and the "Re-grade (v2 extractor)" summary section | v2 superseded. |
| `scripts/analyze_reproduction.py` | Step 1 greedy reproduction tables and stop rule for the azr_boxed runs (`repro_table*.csv`) | azr_boxed reproduction superseded. `scripts/report_qwenboxed.py` reports the qwen-boxed reproduction. |
| `scripts/analyze_prompt_elicitation.py` | azr_boxed vs qwen-boxed prompt comparison on MATH-500 | One-off diagnosis that led to the qwen-boxed switch. |
| `scripts/analyze_sampling_azrboxed.py` | Step 2 p̂ and cutoff tables for the azr_boxed samples, with v1/v2 grades; rewrote `stage1_summary.md` | azr_boxed path removed. The current `scripts/analyze_sampling.py` is the qwen-boxed part of this file. |
| `scripts/run_stage1_generation_azrboxed.py` | Generator with the azr_boxed prompt, the AZR extractor and the `elicitation` mode | azr_boxed path removed. The current `scripts/run_stage1_generation.py` is the qwen-boxed part, reading `configs/stage1.yaml`. |
| `scripts/add_failure_labels.py` | Added failure labels to early generation files after the fact | One-off migration. |
| `scripts/dedupe_generation_jsonl.py` | Removed duplicate `(problem_id, sample_idx)` rows after a resumed job | One-off fix. |
| `scripts/build_stage1_notebook.py` | Generated the first version of `reports/stage1_analysis.ipynb` | One-off. The notebook was later edited by hand, so re-running this would overwrite it. |
| `slurm/stage1_repro.slurm` | Step 1 greedy reproduction, azr_boxed | azr_boxed superseded (`slurm/stage1_qwenboxed.slurm MODE=repro`). |
| `slurm/stage1_sample.slurm` | Step 2 discovery sampling, azr_boxed | azr_boxed superseded (`slurm/stage1_qwenboxed.slurm MODE=sample`). |
| `slurm/stage1_pilot.slurm` | 20-problem sampling pilot, azr_boxed | azr_boxed superseded. |
| `slurm/stage1_elicitation.slurm` | MATH-500 greedy with the qwen-boxed prompt (elicitation mode, AZR extractor, no stop ids) | One-off diagnosis. Its outputs (`outputs/stage1/prompt_elicitation/`, re-graded with the harness) are still the MATH-500 greedy numbers in the summary. |
| `slurm/run_notebook.slurm` | Ran `notebooks/01_format_check.ipynb` on a GPU node | Goes with that notebook. |
| `notebooks/01_format_check.ipynb` | First prompt-format check of base vs AZR (outputs cleared) | One-off diagnosis before Stage 1. |
| `PROJECT_SUMMARY.md` | Write-up of the October format study (AZR vs base on MATH-500 under several prompt formats, `notebooks/01_format_check.ipynb`) | Pre-Stage 1 diagnosis. The current setup and results are in `docs/` and `README.md`. |
