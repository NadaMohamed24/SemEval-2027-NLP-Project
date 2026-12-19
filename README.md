# SemEval 2027 Project — [TEAM NAME]

**Status:** Initial repository scaffold; task-specific code and results are pending.  
**Selected task/subtask:** TODO — use the exact official SemEval task name.  
**Course code:** TODO | **Coordinator:** TODO | **Platform/team ID:** TODO

## Project requirements checklist

- [ ] Select one official SemEval-2027 task/subtask and review its task-specific rules.
- [ ] Register the team; retain non-sensitive proof in `docs/registration/`.
- [ ] Implement at least one simple baseline.
- [ ] Report the organizers' baseline, where available.
- [ ] Implement at least one advanced approach beyond course scope.
- [ ] Compare at least three variants with controlled changes.
- [ ] Use the official metric; report development and test separately.
- [ ] Report multiple random seeds where practical.
- [ ] Generate predictions in the official format and submit to the official leaderboard.
- [ ] Perform quantitative and qualitative error analysis with concrete examples.
- [ ] Provide reproducible code, environment file, fixed seeds, and detailed instructions.
- [ ] Follow data/model/external-resource/submission rules; never use test labels.
- [ ] Cite external datasets, models, libraries, and code.
- [ ] Declare AI-assistant use in this README and in the paper.
- [ ] Record each member's model-development and optimization contributions.
- [ ] Prepare the 5–7 minute presentation/demo and individual discussion.

## Official task information — complete from the task website

| Field | Value |
|---|---|
| Official task/subtask | TODO |
| Official task URL | TODO |
| Task overview paper | TODO |
| Objective and input/output | TODO |
| Languages | TODO |
| Dataset URL/version | TODO |
| Data licence and terms | TODO |
| External data/model restrictions | TODO |
| Official metric | TODO |
| Prediction/submission format | TODO |
| Submission platform and limits | TODO |
| Evaluation period | TODO |
| Team registration evidence | `docs/registration/` |

The task-specific website takes precedence over the general SemEval task list.

## Repository layout

```text
configs/                  task and experiment YAML configurations
data/                     data instructions; raw data normally stays out of Git
docs/                     registration, decisions, references, contributions
paper/                    paper outline and references
reports/                  experiment records, metrics, figures, errors, submissions
scripts/                  command-line entry points
src/semeval_project/      reusable Python package
  data/                   loading and validation
  models/                 baseline and advanced systems
  evaluation/             official metric adapter
  analysis/               error analysis
tests/                    automated tests
README.md
requirements.txt
pyproject.toml
.gitignore
.env.example
```

## Setup (Windows PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If activation is blocked, call `.\.venv\Scripts\python.exe` instead of `python`.

## Setup (macOS/Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Reproducible workflow

The scripts are entry-point scaffolds. They are **not complete experiments** until task-specific data/model/metric code is added and tested.

```bash
python scripts/validate_data.py --config configs/task.yaml
python scripts/train.py --config configs/baseline.yaml --seed 42
python scripts/train.py --config configs/advanced.yaml --seed 42
python scripts/evaluate.py --config configs/evaluation.yaml --split dev
python scripts/run_ablation.py --config configs/ablations.yaml
python scripts/predict.py --config configs/submission.yaml --split test
python scripts/validate_submission.py --config configs/submission.yaml
python scripts/error_analysis.py --config configs/error_analysis.yaml
```

For every run, record the Git commit, config, config hash, seed, data/split version, model/checkpoint, preprocessing, hyperparameters, software/hardware, command, metrics, prediction path, and output checksum. Do not claim bit-for-bit determinism unless verified.

## Experiments

At least three variants must be compared with controlled changes. Change one factor at a time where possible.

| Run | System | Controlled change | Seed | Dev official metric | Test/leaderboard | Config |
|---|---|---|---:|---:|---:|---|
| B-01 | Simple baseline | Reference | 42 | Pending | Pending | `configs/baseline.yaml` |
| S-01 | Advanced system | Advanced method | 42 | Pending | Pending | `configs/advanced.yaml` |
| A-01 | Ablation 1 | TODO | 42 | Pending | Pending | `configs/ablations.yaml` |
| A-02 | Ablation 2 | TODO | 42 | Pending | Pending | `configs/ablations.yaml` |
| A-03 | Ablation 3 | TODO | 42 | Pending | Pending | `configs/ablations.yaml` |

Use the exact official metric as the primary metric. Do not substitute a convenient metric. Keep development results separate from official test/leaderboard results.

## Error analysis

Include error counts/rates, meaningful permitted subsets, concrete correct/incorrect development examples, likely causes, and limitations. Clearly separate observations from hypotheses. Never inspect hidden test labels.

## Submission log

| Submission ID | Date | System/commit | Split | Official score | Notes |
|---|---|---|---|---:|---|
| Pending | Pending | Pending | Pending | Pending | Not submitted |

## Team contributions

Every member must contribute to implementation and the paper. The course document explicitly says a contribution cannot consist only of visualization, evaluation, writing, or presentation; contributions must include experiments for optimization and model creation toward the task goal.

| Member | Model/method developed | Experiments and optimization owned | Analysis/paper contribution |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

Keep this table consistent with `docs/CONTRIBUTIONS.md` and the paper appendix.

## External resources and AI-tool declaration

List every external dataset, pretrained model, library, repository, and substantial code source in `docs/REFERENCES_AND_RESOURCES.md`, including version, URL/citation, licence, and use.

**AI-tool declaration (complete before submission):** TODO — identify AI tools actually used and describe their use in coding, debugging, analysis, or writing. The team remains responsible for all submitted work and must be able to explain it.

## Scientific paper

Use the official SemEval/ACL template. The paper must be in English, include all members as authors, and contain at least five pages of content excluding references. Required sections: abstract; introduction; background/related work; system description; experimental setup; results; analysis/discussion; conclusion/future work; ethics/limitations and AI-tool declaration; references; author contribution statement. See `paper/README.md`.

## Integrity

Never fabricate results, citations, leaderboard submissions, or contribution claims. Never use test labels. Follow the task's data, model, and submission rules.
