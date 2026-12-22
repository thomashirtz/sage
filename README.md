# SAGE: Formalization with Semantic Correction

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027%20Accepted-blue)](https://openreview.net/forum?id=VyjoOOHmbn)
[![arXiv](https://img.shields.io/badge/arXiv-2609.35790-b31b1b)](https://arxiv.org/pdf/2609.35790)
[![OpenReview](https://img.shields.io/badge/OpenReview-Forum-8c1b13)](https://openreview.net/forum?id=VyjoOOHmbn)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

> **Accepted at ICLR 2027** — *Sage: Formalization with Semantic Correction*
> [Paper (arXiv PDF)](https://arxiv.org/pdf/2609.35790) · [OpenReview](https://openreview.net/forum?id=VyjoOOHmbn)

**SAGE** (*Semantic Agent-Guided Formalization Engine*) is a modular, training-free multi-agent autoformalization framework for **Lean 4 + Mathlib**. It decouples mathematical intent extraction from Lean syntax generation and refines candidate statements through a dual-signal **Lean 4 Compiler + Multi-Dimensional Semantic Rater** correction loop.

---

## Architecture

Every problem flows as an explicit dataclass (`sage.schemas.State`) through stateless `TransformAgent` stages configured via Hydra:

```
MathProblem -> State
  ├── 1. Proof Distiller         (distil_wp_v1 / distil_wop_v1)
  ├── 2. Statement Preprocessor  (preprocess_wp_v1 / preprocess_wop_v1)
  ├── 3. Statement Formalizer    (formalize_wp_v2 / formalize_wop_v2)
  ├── 4. Statement Formatter     (format_v16)
  └── 5. Dual-Signal Correction Loop (up to T rounds)
        ├── Lean 4 Verifier      (lake env lean --json)
        ├── Semantic Rater       (rater_v16_{sage,metric,generate} or rater_v10 [paper])
        ├── Acceptance Gate      (compiles ∧ 7-dimension semantic thresholds)
        └── Statement Corrector  (correct_v5)
```

- **State-passing OOP design:** Every stage inherits from `TransformAgent[State]` and returns a `StepResult[State]`, keeping full per-round verification reports, ratings, and LLM traces on disk (`sample_XX.json` + `sample_XX_statement.lean`).
- **Hydra-first configuration:** Swap models, prompts, datasets, or ablations cleanly from the CLI without editing code. All prompt templates live in [`configs/prompts/`](configs/prompts/).

---

## Repository Layout

```text
sage/
├── configs/
│   ├── _base.yaml               # Shared defaults
│   ├── sage.yaml                # Default SAGE (with-proof, rater_v16_sage, T=5)
│   ├── sage_paper.yaml          # Paper reproduction preset (omni_math_300, rater_v10, T=5)
│   ├── sage_wop.yaml            # Statement-only (without-proof) SAGE preset
│   ├── ablation_*.yaml          # Full 2x3x2 paper ablation matrix (monolithic/decompose x none/syntax/dual x wp/wop)
│   ├── eval_judge.yaml          # Post-hoc Goedel-SM 4-query faithfulness judge
│   ├── eval_witness.yaml        # Post-hoc witness leakage audit
│   ├── eval_pairwise.yaml       # Post-hoc blind position-swapped A/B judge
│   ├── llm/                     # q3_32b.yaml, q36_27b.yaml, q38_27b.yaml
│   ├── agents/                  # Hydra agent definitions
│   ├── prompts/                 # Paper prompts + rater_v16_{sage,metric,generate}
│   ├── fragments/               # Semantic gate thresholds & Hydra defaults
│   └── dataset/                 # Paper benchmarks (omni_math_300, imo_*, gate cal.) + custom
├── data/                        # Exact benchmark JSONs used in the paper
│   ├── omni_math_300.json       # Omni-MATH 300-problem split (N=300, default)
│   ├── imo_formalized.json      # Historical IMO formalized via Compfiles (N=223)
│   ├── imo_unformalized.json    # Unformalized IMO frontier (N=175)
│   ├── consistency_check.json   # Semantic gate calibration benchmark (N=859)
│   └── proofnet_verif.json      # Semantic gate calibration benchmark (N=3752)
├── infra/                       # Minimal single-GPU .venv + download + vLLM + LiteLLM
├── src/sage/                    # Core Python package
├── tests/                       # Offline pytest suite
└── verify/                      # Lean 4 + Mathlib project (v4.29.0-rc2)
```

---

## Quickstart

### 1. Python Environment

```bash
bash infra/setup_venv.sh          # Core package + HF tokenizers + pytest
# Or include vLLM + LiteLLM for local GPU serving:
bash infra/setup_venv.sh --serve
source .venv/bin/activate
```

### 2. Lean 4 + Mathlib Workspace

Install [`elan`](https://github.com/leanprover/elan) (Lean toolchain manager), then download prebuilt Mathlib oleans matching `verify/lean-toolchain` (`leanprover/lean4:v4.29.0-rc2`):

```bash
cd verify
lake exe cache get
lake build
cd ..
```

> If you already maintain a built Lean 4 + Mathlib directory elsewhere, point SAGE to it without rebuilding:
> `export SAGE_VERIFY_DIR=/path/to/your/verify`

### 3. Download & Serve a Model (Single GPU)

Supported out-of-the-box LLM configs:
- `q3_32b` — `Qwen/Qwen3-32B-FP8`
- `q36_27b` — `Qwen/Qwen3.6-27B-FP8` *(paper default)*
- `q38_27b` — `Qwen/Qwen3.8-27B-FP8`

```bash
# Download model weights into $HF_HOME
bash infra/download_model.sh q36_27b

# Launch single-GPU vLLM (:8001) + LiteLLM proxy (:8000)
bash infra/serve_stack.sh q36_27b
```

To use an existing OpenAI-compatible endpoint instead, set `SAGE_API_BASE` (and optionally `SAGE_API_KEY`) or override `llm.formalizer.instantiate.base_url` on the CLI.

---

## Running SAGE

### Default SAGE (latest `rater_v16_sage`, with proofs)

```bash
python -m sage.pipelines.formalize --config-name sage
```

Available rater prompts (`prompts@agents.statement_rater.prompts=<name>`):
- `rater_v16_sage` *(default)* — permits open-ended (Path O) & answer-integrated (Path I); forbids placeholders/multiple sorries (Path P) via `form_integrity`.
- `rater_v16_generate` — strictly open-ended (Path O only); forbids both answer injection (`injection`) and placeholders/multiple sorries (`form_integrity`).
- `rater_v16_metric` — permits all three paths (Path O, I, P) without `form_integrity` penalty, for external alignment benchmarks (`consistency_check`, `proofnet_verif`).
- `rater_v10` — original paper rater (`sage_paper.yaml`).

### Paper Reproduction (`rater_v10`, `q36_27b`)

```bash
# Omni-MATH (N=300, T=5) — default dataset for sage_paper
python -m sage.pipelines.formalize --config-name sage_paper \
  runtime.statement_correction_loop.max_rounds=5 \
  runtime.num_workers=8

# IMO-Formalized (N=223, T=10) or IMO-Unformalized (N=175, T=10)
python -m sage.pipelines.formalize --config-name sage_paper \
  dataset=imo_unformalized \
  runtime.statement_correction_loop.max_rounds=10 \
  runtime.num_workers=8
```

### Common Hydra Overrides

```bash
# Without-proof (statement-only) pipeline
python -m sage.pipelines.formalize --config-name sage_wop

# Switch backbone model to Qwen3.8-27B or Qwen3-32B
python -m sage.pipelines.formalize --config-name sage \
  llm@llm.formalizer=q38_27b llm@llm.rater=q38_27b

# Swap rater prompt directly from CLI
python -m sage.pipelines.formalize --config-name sage \
  prompts@agents.statement_rater.prompts=rater_v10

# Paper ablations (2x3 matrix x {wp, wop})
python -m sage.pipelines.formalize --config-name ablation_monolithic_wp
python -m sage.pipelines.formalize --config-name ablation_monolithic_syntax_wp
python -m sage.pipelines.formalize --config-name ablation_monolithic_dual_wp
python -m sage.pipelines.formalize --config-name ablation_decompose_wp
python -m sage.pipelines.formalize --config-name ablation_decompose_syntax_wp
# (append `_wop` instead of `_wp` for Answer-Agnostic variants, and add
# `prompts@agents.statement_rater.prompts=rater_v10` to pin the paper rater)

# Resume an interrupted run (quote paths containing `=`)
python -m sage.pipelines.formalize --config-name sage \
  "runtime.resume_dir='output/ts=YYMMDD_HHMMSS-sage-q36_27b'"
```

---

## Evaluation & Audits (Paper Metrics)

After running formalization, run any of the paper evaluations on a saved run directory (`output/ts=.../`):

```bash
# 1. Goedel-SM 4-query faithfulness consensus judge (CC / FC / Pass)
python -m sage.pipelines.evaluate --config-name eval_judge \
  "eval.run_dir='output/ts=YYMMDD_HHMMSS-sage-q36_27b'"

# 2. Witness leakage audit (check_witness_v2)
python -m sage.pipelines.evaluate --config-name eval_witness \
  "eval.run_dir='output/ts=YYMMDD_HHMMSS-sage-q36_27b'"

# 3. Blind position-swapped pairwise semantic comparison (Run A vs Run B)
python -m sage.pipelines.evaluate --config-name eval_pairwise \
  "eval.run_a='output/ts=...-sage-q36_27b'" \
  "eval.run_b='output/ts=...-monolithic-q36_27b'"
```

---

## Paper Benchmarks (`data/`) & Custom Datasets

All five benchmark splits evaluated in the paper are bundled under `data/` with matching Hydra configs under `configs/dataset/`:

| Hydra override | File | Problems | Role in Paper |
| :--- | :--- | ---: | :--- |
| `dataset=omni_math_300` | `data/omni_math_300.json` | 300 | Main benchmark (Goedel-Prover-V2 Omni-MATH 300 split; answer-aware & answer-agnostic) |
| `dataset=imo_formalized` | `data/imo_formalized.json` | 223 | Historical IMO 1959–2024 with community Lean 4 references (`compfiles`) |
| `dataset=imo_unformalized` | `data/imo_unformalized.json` | 175 | Complementary unformalized IMO frontier (zero-shot generalization) |
| `dataset=consistency_check` | `data/consistency_check.json` | 859 | External semantic gate calibration (gold `human_check` labels) |
| `dataset=proofnet_verif` | `data/proofnet_verif.json` | 3,752 | External semantic gate calibration (gold `verif_correct` labels) |

For a quick local smoke test, slice any benchmark via `dataset.limit=4` (e.g., `python -m sage.pipelines.formalize --config-name sage dataset.limit=4`).

### Custom Datasets

SAGE loads any JSON list or JSONL file where each entry contains a problem statement (and optionally an informal proof and name):

```json
[
  {
    "name": "problem_001",
    "statement": "Prove that for all integers a, b, ...",
    "proof": "Let a = 2k and b = 2m ..."
  }
]
```

Map custom column names via Hydra:
`dataset=custom dataset.file_path=data/my_bench.jsonl dataset.statement_key=problem dataset.proof_key=solution`

---

## Development & Tests

```bash
pytest -q
```

---

## Citation

If you find SAGE useful in your research, please cite our ICLR 2027 paper:

```bibtex
@inproceedings{hirtz2027sage,
  title     = {Sage: Formalization with Semantic Correction},
  author    = {Thomas Hirtz and Farzad Jafarrahmani and Abdelmouksit Sagueni and Xiang Zhou and Wenping Deng and Liang Zhang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2609.35790},
  archivePrefix = {arXiv},
  url       = {https://openreview.net/forum?id=VyjoOOHmbn}
}
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
