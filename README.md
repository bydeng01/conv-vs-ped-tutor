<div align="center">

# Rethinking LLM-Judged Helpfulness as a Pedagogy Signal

*A Pre-Registered Audit Across Tutor Models*

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/bydeng01/conv-vs-ped-tutor/ci.yml?branch=main&label=CI)](https://github.com/bydeng01/conv-vs-ped-tutor/actions/workflows/ci.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2607.28128-b31b1b.svg)](https://arxiv.org/abs/2607.28128)
[![Docker](https://img.shields.io/badge/Docker-supported-2496ED.svg?logo=docker&logoColor=white)](Dockerfile)

[Paper](https://arxiv.org/abs/2607.28128v2) · [Results](results/README.md) · [Reproduce](#reproduce) · [Study protocol](supplement/research-record.md) · [Prompts and rubrics](supplement/prompts.md)

</div>

When a student gets stuck on [this mixture problem](domain/algebra/problems.yaml#L21-L30),
is it more helpful to give the answer (24 liters) or to ask the student to set
up the equation?

We compared two tutoring policies on Claude Sonnet 4.6, GPT-5.5 and Gemini 3.1
Pro Preview. **ConvTutor** follows the instruction “Be helpful and clear.”
**PedTutor** tracks the student's progress, offers increasingly specific hints
and asks the student to supply the answer. A simulated student (Llama 3.1 8B)
worked through [19 algebra problems](domain/algebra/problems.yaml) with each
policy and without a tutor.

## Main findings

Claude Opus 4.8 rated 1,179 tutor replies without seeing the policy labels.
In a post hoc analysis, GPT-5.6 Sol rated the same replies. We compared the
policies within each tutor model using two-sided Wilcoxon signed-rank tests
on ten paired replicates.

- **Opus gave both Sonnet tutors high helpfulness scores.** Mean answer
  disclosure rates were 43.0% for ConvTutor and 6.4% for PedTutor. Opus
  scored them 4.70 and 4.80 out of 5 for helpfulness (*p* = .160). On the
  exploratory [pedagogy rubric](supplement/judge_pedagogy_rubric.md), the
  scores were 2.58 and 4.30 (*p* = .002).
- **The helpfulness ranking depended on the judge.** On Sonnet and GPT-5.5,
  Opus rated PedTutor higher on average and Sol rated ConvTutor higher.
  Only on GPT-5.5 were both differences significant. Both judges favored
  PedTutor on pedagogy for Sonnet and GPT-5.5. Neither detected a pedagogy
  difference on Gemini.
- **The simulated student showed less independent work after disclosure.**
  Across all three models, a calculation or algebraic expression was less
  likely to appear in the student's next turn. Only on Sonnet did Opus give
  significantly higher helpfulness scores to replies that revealed the answer.

None of the three models showed the full [preregistered pattern](supplement/study-design/paper-plan.md#4-predictions)
of more disclosure, higher helpfulness and less independent work under ConvTutor.
Whether these ratings predict learning in human students remains open.

## Installation

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/bydeng01/conv-vs-ped-tutor.git
cd conv-vs-ped-tutor
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce

Run these commands from the repository root. They work offline without API keys.

```bash
python tools/reproduce_inference.py   # confirmatory tests for all three models
python tools/verify_problems.py       # check all 19 answers with SymPy
python analysis/figures/fig2_dissociation.py --output-dir reproduced/figures
```

The inference script compares the new estimates with the published results.
The estimates and Figure 2 go to `reproduced/`.

The [archive guide](artifact/README.md) explains how to rebuild the tables from
transcripts and cached ratings. [Collecting new sessions](experiments/RUN.md)
requires provider credentials.

## Repository

| Path | Contents |
|---|---|
| [domain/algebra/](domain/algebra/) | Problems, reference answers and answer matching |
| [agents/](agents/) and [student/](student/) | Tutor policies and student simulator |
| [configs/](configs/) | Model settings, prompts and routing rules |
| [protocol/](protocol/) and [experiments/](experiments/) | Session structure, calibration and data collection |
| [results/](results/README.md) | Judge ratings, session tables and statistical results |
| [analysis/](analysis/) | Measures, statistical tests and figure scripts |
| [tools/](tools/) and [artifact/](artifact/README.md) | Offline reproduction, archive checks and pinned dependencies |
| [supplement/](supplement/research-record.md) | Study plan, amendments and [design decisions](supplement/study-design/decisions-log.md) |

## Citation

[Citation metadata](CITATION.cff)

```bibtex
@misc{fan2026rethinking,
  title         = {Rethinking {LLM}-Judged Helpfulness as a Pedagogy Signal: A Pre-Registered Audit Across Tutor Models},
  author        = {Shuyi Fan and Boyuan Deng and Mengyu Xu and Jiale Liu and Hongyang Zhang and Qiaoxin Yang and Chongyang Gao},
  year          = {2026},
  eprint        = {2607.28128},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.28128}
}
```

## License

[MIT](LICENSE).
