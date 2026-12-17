# Student and problem calibration

Before confirmatory collection, the authors tested whether the student struggled with unaided algebra and whether a conversational tutor revealed answers during training. These checks guided the choice of student and problems. The [calibration set](../domain/algebra/calibration.yaml) is separate from the [19 study problems](../domain/algebra/problems.yaml).

From the repository root, run the original exploratory configuration using `GROQ_API_KEY` for the student and `CEREBRAS_API_KEY` for the tutor:

```bash
python experiments/calibrate.py --backend live --models configs/models.free.yaml
```

The script runs each problem from a fresh context and reports unaided accuracy, final-answer marker frequency, and ConvTutor's leakage rate. It saves the report and transcripts under the printed `logs/calib-*/` directory. The exploratory calibration aimed for 20–40% unaided accuracy and roughly 20% or more leaking tutor turns.

To check isolated difficulty on the study problems with the Llama serving configuration, use `OPENROUTER_API_KEY` and run:

```bash
python experiments/calibrate.py --backend live --models configs/models.yaml \
  --domain domain/algebra/problems.yaml --cold-only
```

The student starts each problem with an empty context in this diagnostic. During the experiment it retained earlier exchanges across problems, including during the unaided probes. The live [confirmatory runbook](RUN.md) gives the final preflight criteria.
