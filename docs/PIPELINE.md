# Pipeline and architecture

This guide explains each step in more detail than the [README](../README.md).

## The idea in one line

Language-model agents handle **language**, the ML model handles **prediction**, and humans handle **risk**.

## Design drawing

![Architecture](architecture.png)

This is the planned design. The current prototype differs in three ways:

- Steps are logged to local files, not to LangSmith.
- The Extractor has not been fine-tuned yet.
- The auto report is printed on screen. There is no clinician dashboard.

"True NEISS Columns" are the human-coded fields. They are used for training and testing only, never when a new case is predicted.

## Steps in the code

All steps are nodes of one LangGraph `StateGraph` in `src/graph.py`. They share one state object that holds the note,
the fields, the errors, the probabilities, the explanation and the final route.

| # | Node | File | Type |
|---|---|---|---|
| 1 | `mask` | `masking.py` | Python |
| 2 | `extract` | `extractor.py` | Language model |
| 3 | `validate` | `validator.py`, `rag.py` | Python + language model |
| 4 | `retry` | `graph.py` | Python |
| 5 | `route_features` | `graph.py`, `products.py` | Python |
| 6 | `specialists_meta` | `stack.py` | ML model |
| 7 | `shap` | `explain.py` | Python |
| 8 | `explain` | `explain.py` | Language model + Python check |
| 9 | `gate` | `gate.py` | Python |

### 1. Mask

21 word patterns that reveal the outcome are replaced with `[MASK]`, such as ADMIT, TRANSFER, DOA, DIED and DISCHARGE.
Without this, a model could "predict" the answer just by reading it. After masking, 0% of notes contain any of these patterns.

### 2. Extractor agent

- Model: `qwen2.5:3b`, running locally with Ollama. Temperature is 0, so answers stay as stable as possible.
- It picks **named options** such as "wrist" or "fracture". Python then changes the names into NEISS codes. In early
  trials, a small model made mistakes when it had to pick code numbers directly.
- The answer must follow a fixed JSON format, so it can only choose valid options.
- Its prompt holds the coding rules and 4 worked examples taken from the training data.

The 14 fields: Age, Gender, Hispanic, Body_Part, Diagnosis, Body_Part_2, Diagnosis_2, Product_1, Product_2, Product_3,
Location, Fire_Involvement, Alcohol, Drug.

### 3 and 4. Validator agent and retry

**Rule checks**

1. Every code is a valid NEISS code.
2. Age is in a valid range. Under 2 years, NEISS writes age as 200 + months, so 8 months is 208.
3. A second body part and a second diagnosis must appear together, or not at all.
4. Fire can only be set if the note mentions fire, flames, burns or smoke.
5. Every product code exists in the product list.
6. Age and sex match the start of the note ("34YOF" is a 34-year-old female).

If a check fails, the error message goes back to the Extractor (at most 2 retries). If it still fails, any invalid value is
replaced with "not recorded" and the case is flagged for a doctor.

**Product search (RAG)**

There are about 800 product codes, too many for a prompt. So the Extractor writes a short phrase such as "stairs", the
5 most similar product titles are found with MiniLM embeddings and FAISS, and the language model picks one of them.

### 5. Router

Each product code is changed into one of 14 product groups. The fields are then split among the specialists.

### 6. Specialists and meta-learner

| Specialist | Fields it sees |
|---|---|
| Injury | Body_Part, Body_Part_2, Diagnosis, Diagnosis_2 |
| Patient | Age, Gender, Hispanic |
| Mechanism | the 3 product groups, Location, Fire_Involvement |
| Behavior | Alcohol, Drug |

Each specialist is a `HistGradientBoostingClassifier` that gives 5 probabilities. Isotonic calibration adjusts them so they are
closer to real frequencies. The 4 × 5 = 20 numbers then go into a logistic regression, the meta-learner, which gives the final
5 probabilities.

This model was trained earlier on human-coded data. This project loads it and does not retrain it.

### 7. SHAP

SHAP shows how much each field pushed the prediction up or down. Each specialist uses at most 5 fields, so the
exact values can be calculated by trying every combination, compared with 100 random training cases.

### 8. Explainer agent

The Explainer sees only the prediction, the probabilities and the top factors, never the original note. It writes 2 to 4 sentences.
A code check then confirms that every number in the note was in its input.

### 9. Human gate

A case goes to a doctor if **any** of these is true:

- The Validator gave up.
- The highest probability is below 50%.
- The prediction is Transferred or Fatality.

Otherwise it becomes an auto report.

## Data

- Source: NEISS 2023, 338,262 rows. "Left without being seen" and "not recorded" rows are removed, leaving 329,754.
- Split: 230,827 training rows and 98,927 test rows, with a fixed random seed (42).
- The disposition is never shown to the language model.
- Fields that describe the hospital sample (Stratum, PSU, Weight) and the patient's race are never used.

## The trained model files

These two files go in `models/stack/` and are not part of the repository.

**`stacked_pipeline.joblib`** is a dictionary with:

| Key | Content |
|---|---|
| `specialists` | the 4 trained classifiers, by name |
| `calibrators` | for each specialist, one isotonic calibrator per class |
| `feature_subsets` | the field names each specialist uses, in order |
| `meta_learner` | the trained logistic regression |
| `classes` | `[0, 2, 3, 4, 5]` = Released, Hospitalized, Transferred, Observation, Fatality |
| `specialist_order` | Injury, Patient, Mechanism, Behavior |

**`oof_predictions.npz`** holds `oof_train_cal`, the calibrated specialist probabilities for the training rows. SHAP uses their
average as the starting point for the meta-learner.

The files were tested with scikit-learn 1.8.0.
