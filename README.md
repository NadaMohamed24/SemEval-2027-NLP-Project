# SemEval-2027 Task 2: DiCo-NLI

This repository contains our team project for **SemEval-2027 Task 2: Disentangled Conceptual Natural Language Inference (DiCo-NLI)**.

We participate in **Track 1: English**, developing, evaluating, and comparing different approaches for classifying sentence pairs according to their semantic relations.

## Repository Structure

```text
SemEval-2027-NLP-Project/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── .env.example
│
├── configs/
│   ├── task.yaml
│   ├── baseline.yaml
│   └── final_system.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── shared/
│   └── baseline/
│
├── members/
│   ├── member_1/
│   │   ├── configs/
│   │   └── src/
│   ├── member_2/
│   │   ├── configs/
│   │   └── src/
│   ├── member_3/
│   │   ├── configs/
│   │   └── src/
│   └── member_4/
│       ├── configs/
│       └── src/
│
├── final_system/
│   ├── src/
│   ├── evaluation/
│   └── outputs/
│
├── src/
│   └── semeval2027/
│       └── __init__.py
│
└── tests/
```

### Directory Responsibilities

| Directory | Purpose |
|---|---|
| `configs/` | Shared task, baseline, and final-system configurations. |
| `data/raw/` | Original datasets obtained from the official task repository. |
| `data/processed/` | Cleaned, transformed, and prepared datasets. |
| `docs/` | Project documentation, references, decisions, and contribution records. |
| `shared/baseline/` | The baseline implementation shared by all team members. |
| `members/` | Individual implementations and experiments developed by each member. |
| `final_system/` | The integrated system selected by the team, including its implementation, evaluation, and outputs. |
| `src/semeval2027/` | Reusable Python package code shared across the project. |
| `tests/` | Automated tests for project components. |

## Task Overview

**SemEval-2027 Task 2: DiCo-NLI**

- Track: 1
- Language: English
- Task: Natural Language Inference (NLI)
- Input: A pair of sentences.
- Output: One of four semantic relation labels.

### Classification Labels

| Label | Description | ID |
|---|---|---:|
| EQUIVALENCE | Both sentences entail each other. | 0 |
| FORWARD_ENTAILMENT | The first sentence entails the second. | 1 |
| BACKWARD_ENTAILMENT | The second sentence entails the first. | 2 |
| NEGATIVE_OTHER | None of the above relations holds. | 3 |

Official task repository:  
https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI

## Setup

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If virtual environment activation is blocked, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Team Experimentation Workflow

The project separates individual experimentation from the shared baseline and final integrated system.

### 1. Shared Baseline

All team members use the same baseline implementation located in:

```text
shared/baseline/
```

Its configuration is maintained in:

```text
configs/baseline.yaml
```

### 2. Individual Experiments

Each member develops and evaluates their own approaches independently.

```text
members/member_1/
members/member_2/
members/member_3/
members/member_4/
```

Each member can maintain multiple models and experiments inside their own `src/` and `configs/` directories.

### 3. Final System

After comparing the individual approaches, the team selects the most suitable system for integration.

The integrated implementation and its evaluation are maintained in:

```text
final_system/
```

The final system should be evaluated against the shared baseline and other relevant experimental approaches.

## Evaluation

The official task evaluation includes:

- **Weighted F1:** Evaluates classification performance while accounting for class frequencies.
- **SoftCons:** Measures consistency of directional predictions across sentence-pair reversals.
- **HardCons:** Measures consistency of predictions with the expected reversed-pair relationship.

Additional diagnostic metrics may include:

- Macro F1
- Accuracy
- Per-class precision, recall, and F1
- Confusion matrix

Development evaluation must use the official development data and reference annotations.

Do not use hidden test labels for model selection or experimentation.

## Reproducibility

Every experiment should record:

- Experiment name and responsible team member.
- Git commit hash.
- Configuration file and its values.
- Random seed.
- Dataset and split version.
- Preprocessing and feature extraction steps.
- Model architecture and pretrained checkpoint.
- Hyperparameters.
- Python and library versions.
- Training and evaluation commands.
- Development metrics.
- Model checkpoint and prediction locations.

Use fixed seeds where possible and document any sources of nondeterminism.

Model checkpoints should not be committed directly to Git when they are too large. Document their download location and exact version instead.

## Experiment Tracking

All experiments should be documented consistently.

| Experiment | Owner | Approach | Configuration | Dev Results |
|---|---|---|---|---|
| Shared Baseline | Team | Simple baseline | `configs/baseline.yaml` | Pending |
| Experiment 1 | Member 1 | To be documented | Member configuration | Pending |
| Experiment 2 | Member 2 | To be documented | Member configuration | Pending |
| Experiment 3 | Member 3 | To be documented | Member configuration | Pending |
| Experiment 4 | Member 4 | To be documented | Member configuration | Pending |
| Final System | Team | Selected integrated approach | `configs/final_system.yaml` | Pending |

Ablation studies and additional experiments should be documented under the responsible member's experiment records.

Compare controlled changes whenever possible, changing one component at a time to understand its contribution.

## Data Management

- Keep original official datasets in `data/raw/`.
- Store cleaned and transformed datasets in `data/processed/`.
- Never overwrite the original official data.
- Do not commit large datasets or restricted files unless permitted.
- Document dataset sources, preprocessing, and transformations.
- Keep development and test data separate.

## External Resources and AI Tools

All external resources used in the project must be documented in `docs/`, including:

- External datasets.
- Pretrained models.
- Libraries and frameworks.
- Repositories and reused code.
- AI tools used during development.

Include relevant versions, URLs, citations, licences, and descriptions of how each resource was used.

The team must also declare AI-tool usage according to the official project requirements. All submitted work remains the responsibility of the team.

## Scientific Paper

The team will prepare a scientific paper following the official SemEval/ACL formatting requirements.

The paper should document:

1. Abstract
2. Introduction
3. Background and Related Work
4. System Description
5. Experimental Setup
6. Results
7. Analysis and Discussion
8. Conclusion and Future Work
9. Ethics and Limitations
10. AI-Tool Declaration
11. References
12. Author Contributions

All team members should be appropriately acknowledged as authors and their contributions accurately described.

## Project Integrity

- Never fabricate experimental results, citations, or leaderboard submissions.
- Never use hidden test labels.
- Do not claim improvements without supporting evaluation results.
- Document external resources and reused code.
- Report individual contributions accurately.
- Follow the official task rules and submission requirements.

---

**Project:** SemEval-2027 Task 2 – DiCo-NLI  
**Track:** Track 1 – English  
**Repository:** https://github.com/NadaMohamed24/SemEval-2027-NLP-Project
