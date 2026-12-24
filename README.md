# Agentic Disposition Predictor for the Emergency Department

This project reads a short emergency-department (ED) injury note and predicts **what happens to the patient next**.
It also explains the prediction in plain English and decides whether a doctor should check the case.

> **Research prototype.** It is not a medical device and must not be used to make real patient decisions.

## What does it predict?

"Disposition" means where the patient goes after the ED visit. There are 5 possible answers:

| Disposition | Meaning |
|---|---|
| Released | Treated and sent home |
| Hospitalized | Admitted to the hospital |
| Transferred | Sent to another hospital |
| Observation | Kept for some time to be watched |
| Fatality | The patient died |

## Why build this?

Machine-learning (ML) models can already predict disposition, but they need neat, coded columns such as body part,
diagnosis and location. Today a trained person reads each note and fills in those columns by hand.

Here, small AI agents do that reading. The main question is:

> **How much prediction quality do we lose when AI agents fill in the columns instead of a human?**

The notes come from [NEISS](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data), a public United States
database of injuries treated in emergency departments (2023 data).

## How it works

```mermaid
flowchart TD
    A[Injury note] --> B[Step 1: Mask<br/>hide words that give away the answer]
    B --> C[Step 2: Extractor agent<br/>fills in 14 fields]
    C --> D[Step 3: Validator agent<br/>checks fields, looks up products]
    D -- "check failed (max 2 retries)" --> C
    D -- "passed, or gave up and flagged" --> E[Step 4: Router<br/>sends fields to the right specialist]
    E --> F[Step 5: Four ML specialists<br/>Injury, Patient, Mechanism, Behavior]
    F --> G[Step 6: Meta-learner<br/>combines them into 5 probabilities]
    G --> H[Step 7: SHAP<br/>finds what drove the result]
    H --> I[Step 8: Explainer agent<br/>writes a short note]
    I --> J{Step 9: Human gate<br/>confident and low-risk?}
    J -- Yes --> K[Auto report]
    J -- No --> L[Doctor review]
```

1. **Mask.** Words like "ADMITTED" or "TRANSFERRED" reveal the answer, so they are replaced with `[MASK]`.
2. **Extractor agent.** A small language model reads the note and fills in 14 fields (age, body part, diagnosis,
   products, location and so on).
3. **Validator agent.** Simple rules check the fields. For example, "34YOF" must mean age 34 and female.
   If something is wrong, the Extractor gets the error message and tries again, up to 2 times. This step also
   matches product words ("stairs") to one of about 800 official product codes.
4. **Router.** Python code groups the products and sends each field to the right specialist.
5. **Four ML specialists.** Each one looks at a single side of the case: the injury, the patient, how it happened, or
   alcohol and drug use.
6. **Meta-learner.** Combines the four opinions into one probability for each disposition.
7. **SHAP.** Measures which facts pushed the prediction up or down.
8. **Explainer agent.** Turns those facts into a 2 to 4 sentence note. Code then checks that every number in the note is real.
9. **Human gate.** Sends risky or unsure cases to a doctor.

The language model never makes the prediction. It only reads and writes; the ML model predicts, and a human handles the risk.

More detail: [docs/PIPELINE.md](docs/PIPELINE.md). Original design drawing: [docs/architecture.png](docs/architecture.png).

## Example

```
python demo.py "67YOF FELL DOWN STAIRS AT HOME, HIT HEAD. DX: CLOSED HEAD INJURY, LEFT HIP FRACTURE"
```

Shortened output:

```
Age 67 | female | head, internal organ injury | lower leg, fracture | home | stairs

PREDICTION: Fatality
  Released 3%  Hospitalized 27%  Transferred 11%  Observation 9%  Fatality 49%

ROUTE: DOCTOR REVIEW
  - low confidence (top probability 49% < 50%)
  - Transferred/Fatality predictions are screening flags, not decisions
```

This example shows a weakness and the safety net together. The agent wrongly coded the hip as "lower leg", and
"Fatality" is a doubtful prediction. The human gate noticed the low confidence and sent the case to a doctor.

## Results so far

This was a **small pilot on 200 test cases**, not a final result. The language model was used as it is, with no
extra training.

### Human columns vs AI columns

The same 200 cases went through the same ML model twice: once with fields filled in by humans, once by the agents.

![Scores with human-coded columns compared with agent-extracted columns](docs/images/pilot_run_a_vs_b.png)

| Score (higher is better) | Human columns | AI columns |
|---|---|---|
| Macro F1 (overall score, all 5 classes count equally) | 0.457 | 0.298 |
| Balanced accuracy (average of the 5 rows below) | 0.490 | 0.307 |
| Released cases found | 75.8% | 76.7% |
| Hospitalized cases found | 42.5% | 50.0% |
| Transferred cases found | 33.3% | 20.0% |
| Observation cases found | 53.3% | 6.7% |
| Fatality cases found | 40.0% | 0.0% |

**In simple words:** with AI columns, the model still finds Released and Hospitalized cases about as often, but it raises more
false alarms for Hospitalized (40% of those predictions were right, down from 59%). It does badly on the rare classes: none of
the 10 Fatality cases was found.

Rare classes were added on purpose so that every class appears. This means the scores describe the gap between the two
columns, not how the system would score on normal ED traffic.

### How well does the agent fill in the fields?

| Field | Correct |
|---|---|
| Age | 99.5% |
| Gender | 97.5% |
| Diagnosis | 65% |
| Location | 63.5% |
| Body part | 59% |
| Main product (exact code) | 56.5% |
| Main product (correct group out of 14) | 68% |
| Hispanic | 28% (notes almost never mention it) |

Body part and diagnosis are the main weakness. Official coders follow special rules, for example for patients found
in cardiac arrest, and the small model does not know them.

### Agents, safety and speed

| Measure | Result |
|---|---|
| Passed all checks on the first try | 80.5% |
| Correct product was among the 5 suggestions | 82.5% |
| Explanations with no invented numbers | 99.5% |
| Cases sent to a doctor | 70.5% |
| Serious (not Released) cases sent to a doctor | 87.5% |
| Released cases also sent to a doctor | 59.2% |
| Typical time per case (laptop with RTX 3050 GPU) | 5.3 seconds |

The gate catches most serious cases, but it is still too careful: it also sends more than half of the Released cases to a doctor.

## Limitations

- **Small test.** Only 200 cases, with 10 to 15 for each rare class, so those numbers can move a lot.
- **Small model.** A 3-billion-parameter model with 4 examples in its prompt and no extra training.
- **Missing information.** Some facts are often not written in the note: Hispanic origin, drug use, exact location and
  whether the fire department came.
- **Explanations are only partly checked.** The code catches invented numbers, but not a fact linked to the wrong specialist.
- **A bad explanation does not stop the report yet.** If the check finds an invented number, the case is marked, but the human
  gate does not use that mark.

## Run it yourself

You need Python 3.13 and [Ollama](https://ollama.com). A GPU is helpful but not required.

**1. Install**

```
git clone https://github.com/dipanshuagrawal987/agentic-ed-disposition-predictor.git
cd agentic-ed-disposition-predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
```

On Mac or Linux, use `source .venv/bin/activate` instead of `.venv\Scripts\activate`.

**2. Add the files that are not in this repository**

| File | Put it in | Where it comes from |
|---|---|---|
| `neiss2023.csv` | `data/raw/` | Download the 2023 data from the NEISS website and save it as CSV |
| `stacked_pipeline.joblib` and `oof_predictions.npz` | `models/stack/` | The trained ML model. **Not included here**, so the full demo will not run without it |

What the model files must contain is described in [docs/PIPELINE.md](docs/PIPELINE.md#the-trained-model-files).

**3. Prepare the data, then run a case**

```
python -m src.data_prep
python demo.py "34YOF CUT RIGHT HAND ON BROKEN GLASS AT HOME. DX: LACERATION HAND"
```

The first run is slow because the models have to load.

**Run the tests** (these need no data, model files or Ollama)

```
python -m pytest -q tests
```

## What is in each folder

```
demo.py       run one case from start to finish
src/          the pipeline code
  graph.py        connects all the steps (LangGraph)
  masking.py      hides words that give away the answer
  extractor.py    Extractor agent
  validator.py    rule checks
  rag.py          product search
  stack.py        runs the trained ML model
  explain.py      SHAP and the Explainer agent
  gate.py         decides: auto report or doctor review
  data_prep.py    prepares the NEISS data
  schemas.py      field names and official codes
  products.py     product names and groups
  llm.py          all calls to the language model
  config.py       settings
reference/    product codes and product groups
docs/         pipeline guide and architecture drawing
tests/        tests for masking and the rule checks
```

## What comes next

1. Train the Extractor on 15,000 NEISS notes (QLoRA fine-tuning) so it learns the official coding rules.
2. Test on all 98,927 test cases instead of 200.
3. Adjust the human gate once the fields are more accurate.

## Built with

Python, LangGraph, Ollama (Qwen 2.5 3B), Pydantic, sentence-transformers, FAISS and scikit-learn.
