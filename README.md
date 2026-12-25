# ClaimEye — AI-Powered Vehicle Damage & Insurance Fraud Assessment

> **IIIT Megathon project | Team 198**  
> A computer-vision prototype that analyzes a vehicle image, classifies damage, estimates a severity band and indicative repair-cost range, checks image authenticity, and presents an explainability view in a Streamlit dashboard.

---

## Table of contents

- [1. Project overview](#1-project-overview)
- [2. Features](#2-features)
- [3. System architecture](#3-system-architecture)
- [4. Project structure](#4-project-structure)
- [5. Models and their outputs](#5-models-and-their-outputs)
- [6. Complete inference workflow](#6-complete-inference-workflow)
- [7. Dashboard outputs](#7-dashboard-outputs)
- [8. Installation and execution](#8-installation-and-execution)
- [9. Training the models](#9-training-the-models)
- [10. Important implementation notes](#10-important-implementation-notes)
- [11. Limitations and responsible use](#11-limitations-and-responsible-use)
- [12. Team](#12-team)

---

## 1. Project overview

ClaimEye is a prototype for assisting vehicle-insurance claim assessment. A user uploads a vehicle image through a web dashboard. The application runs image-classification and image-analysis steps and combines their results into a claim-oriented summary.

The current implementation covers four main assessment areas:

1. **Damage detection** — determines whether the vehicle image is classified as `Damaged` or `Whole`.
2. **Damage severity** — for an image classified as damaged, predicts `Minor`, `Moderate`, or `Major`.
3. **Image tamper detection** — classifies an image as `Authentic` or `Tampered`.
4. **Fraud-risk and claim-confidence calculation** — combines confidence values and rule-based adjustments to produce a risk label and an overall claim-confidence score.

The dashboard also generates an Error Level Analysis (ELA) image and a Grad-CAM-style heatmap to help users inspect the image analysis.

**Important:** ClaimEye is a decision-support prototype. Its outputs are model predictions and heuristic estimates, not verified repair quotations, proof of fraud, or an insurance claim decision.

## 2. Features

| Feature | What it does |
|---|---|
| Vehicle image upload | Accepts JPG, JPEG, and PNG images. |
| Damage classification | Predicts `Damaged` or `Whole`. |
| Severity classification | Predicts `Minor`, `Moderate`, or `Major` when damage is detected. |
| Indicative cost band | Maps the severity label to a configured rupee range. |
| Tamper classification | Uses a ResNet18-based image classifier to predict authenticity/tampering. |
| Fraud-risk label | Maps a calculated score to `Low`, `Medium`, or `High`. |
| Claim confidence | Calculates a weighted score from damage, severity, and fraud-related confidence values. |
| ELA visualization | Displays pixel differences after JPEG recompression. |
| AI focus heatmap | Displays a Grad-CAM-style visualization from the damage classifier. |
| Interactive dashboard | Streamlit interface with dark/light theme toggle and heatmap-intensity slider. |
| Image metadata extraction | Attempts to read EXIF metadata from the uploaded image. |

## 3. System architecture

```mermaid
flowchart TD
    A["Upload vehicle image"] --> B["Image loading and preprocessing"]
    B --> C["Damage classifier — ResNet18"]
    B --> D["Tamper classifier — ResNet18"]
    C --> E{"Damage prediction"}
    E -->|"Whole"| F["Severity = None; Cost = ₹0"]
    E -->|"Damaged"| G["Severity classifier — ResNet18"]
    G --> H["Severity-based cost band"]
    D --> I["Tamper label and confidence"]
    C --> J["Damage confidence"]
    G --> K["Severity confidence"]
    I --> L["Fraud-risk calculation"]
    J --> L
    K --> L
    F --> M["Claim-confidence aggregation"]
    H --> M
    L --> M
    B --> N["ELA visualization"]
    C --> O["Grad-CAM-style heatmap"]
    M --> P["Streamlit assessment dashboard"]
    N --> P
    O --> P
```

### Main technology stack

- **Language:** Python
- **Deep learning:** PyTorch, Torchvision
- **Image processing:** Pillow, OpenCV, NumPy
- **Dashboard:** Streamlit
- **Visualization:** Matplotlib, OpenCV
- **Model architecture:** ResNet18
- **Explainability:** Grad-CAM-style activation/gradient visualization and ELA

## 4. Project structure

The following structure reflects the source files and model artifacts included in the uploaded project archive. Dataset directories are not included in the archive.

```text
IIIT-MEGATHON-main/
│
├── app/
│   └── app.py
│
├── models/
│   ├── damage_model.pth
│   ├── severity_model.pth
│   ├── tamper_model.pth
│   ├── inference.py
│   ├── train_model.py
│   ├── tamper_model.py
│   ├── tamper_inference.py
│   ├── fraud_model.py
│   └── fraud_inference.py
│
├── utils/
│   ├── aggregator.py
│   ├── explainability.py
│   ├── fraud_detection.py
│   └── preprocessing.py
│
├── ela_temp.jpg
├── requirements.txt
├── README.md
├── .gitattributes
├── .gitignore
└── repo-mirror.git/
```

### Directory responsibilities

| Path | Responsibility |
|---|---|
| `app/app.py` | Streamlit user interface and orchestration of the end-to-end inference pipeline. |
| `models/inference.py` | Loads damage and severity checkpoints and runs their predictions. |
| `models/tamper_model.py` | Defines and trains the ResNet18-based tamper classifier. |
| `models/tamper_inference.py` | Loads the tamper checkpoint and predicts image authenticity. |
| `models/fraud_model.py` | Computes the application's fraud-risk score using tamper confidence and contextual rules. |
| `models/fraud_inference.py` | Contains a separate ELA-based heuristic fraud-scoring implementation. |
| `models/train_model.py` | Trains the severity classifier and plots training/validation curves. |
| `utils/aggregator.py` | Calculates claim confidence and builds a report dictionary and reasoning text. |
| `utils/explainability.py` | Generates the damage model's Grad-CAM-style heatmap overlay. |
| `utils/fraud_detection.py` | Contains image-hash comparison, ELA scoring, and a separate score aggregation helper. |
| `utils/preprocessing.py` | Image resizing/normalization helper and EXIF metadata extraction. |
| `models/*.pth` | Serialized trained model weights used for inference. |
| `requirements.txt` | Python dependency versions. |

**Dataset note:** The training scripts refer to local dataset directories (`data3a/` and `data2/casia2/`). Those directories are not present in the supplied archive. You need to provide the datasets in the expected layout to retrain the models.

## 5. Models and their outputs

The application uses three image-classification stages. The fraud-risk calculation is a rule-based scoring stage rather than a separately trained fraud classifier.

### 5.1 Damage detection model

**Implementation:** `models/inference.py`  
**Architecture:** ResNet18  
**Checkpoint:** `models/damage_model.pth`  
**Number of output classes:** 2  
**Input size:** 224 × 224 RGB image

The image is resized, converted to a tensor, and normalized using ImageNet mean and standard deviation. The model's logits are converted to probabilities using softmax. The class with the highest probability becomes the prediction.

The inference code maps the class index as follows:

| Class index | Application label |
|---:|---|
| `0` | `Damaged` |
| `1` | `Whole` |

The function returns:

```python
damage_type, severity, cost_band, damage_conf, severity_conf
```

If the result is `Whole`, the pipeline immediately returns:

```python
("Whole", "None", "₹0", damage_conf, 0.0)
```

If the result is `Damaged`, the pipeline continues to severity classification.

**Output fields**

- `damage_type`: `Damaged` or `Whole`
- `damage_conf`: softmax probability of the predicted damage class, rounded to two decimal places

> The damage-model training script and its dataset are not included in this archive. The class-index mapping above is what the inference code assumes; verify that the checkpoint was trained with the same class order.

### 5.2 Damage severity model

**Implementation:** `models/inference.py`  
**Training script:** `models/train_model.py`  
**Architecture:** ResNet18 initialized with ImageNet pretrained weights during training  
**Checkpoint:** `models/severity_model.pth`  
**Number of output classes:** 3  
**Input size:** 224 × 224 RGB image

The severity model runs only when the damage classifier predicts `Damaged`.

The inference code maps class indices as follows:

| Class index | Severity |
|---:|---|
| `0` | `Minor` |
| `1` | `Moderate` |
| `2` | `Major` |

The model returns the highest softmax probability as `severity_conf`.

#### Severity-to-cost mapping

The current project does not use a trained cost-regression model. It maps the predicted severity class to a fixed cost band:

| Predicted severity | Configured estimated cost band |
|---|---:|
| Minor | ₹5k–₹10k |
| Moderate | ₹15k–₹25k |
| Major | ₹30k+ |
| Whole / no damage | ₹0 |

These are configured indicative bands, not dynamically calculated repair costs or verified market quotations.

**Training configuration in `train_model.py`**

| Parameter | Value |
|---|---:|
| Architecture | ResNet18 |
| Initialization | `ResNet18_Weights.IMAGENET1K_V1` |
| Classes | 3 |
| Batch size | 8 |
| Epochs | 20 |
| Initial learning rate | 0.001 |
| Optimizer | Adam |
| Loss | CrossEntropyLoss |
| Scheduler | StepLR (`step_size=5`, `gamma=0.1`) |
| Input size | 224 × 224 |

The script uses separate `data3a/training` and `data3a/validation` folders. It prints epoch-level loss and accuracy, tracks the best validation accuracy, plots training/validation accuracy and loss, and saves the resulting state dictionary to `models/severity_model.pth`.

### 5.3 Image tamper detection model

**Model definition/training:** `models/tamper_model.py`  
**Inference:** `models/tamper_inference.py`  
**Architecture:** ResNet18  
**Checkpoint:** `models/tamper_model.pth`  
**Number of output classes:** 2  
**Input size:** 128 × 128 RGB image

The training script expects an `ImageFolder` dataset at `data2/casia2/` with two class folders:

```text
data2/
└── casia2/
    ├── Au/
    └── Tp/
```

The class names are read from the folder names. In inference, the code assumes:

| Class index | Raw class name | Meaning used by the application |
|---:|---|---|
| `0` | `Au` | Authentic |
| `1` | `Tp` | Tampered |

The inference function applies an adaptive rule:

1. It predicts a class and obtains the maximum softmax probability.
2. If the predicted class is `Tp` but confidence is below `0.60`, it changes the label to `Authentic` and changes the displayed confidence to `1 - confidence × 0.5`.
3. A `Tp` prediction with confidence at least `0.70` is labeled `Tampered`.
4. Otherwise, the function returns the label and confidence produced by the preceding logic.

The Streamlit application applies an additional correction: if the returned tamper confidence is below `0.60`, it sets the label to `Authentic` and recalculates the confidence as `1 - confidence × 0.5`.

**Output fields**

- `tamper_label`: `Authentic` or `Tampered`
- `tamper_conf`: confidence-like score from the inference and application calibration rules

**Training configuration in `tamper_model.py`**

| Parameter | Value |
|---|---:|
| Architecture | ResNet18, trained from scratch |
| Classes | 2 |
| Batch size | 16 |
| Epochs | 25 |
| Learning rate | 0.0005 |
| Optimizer | Adam |
| Loss | CrossEntropyLoss |
| Train/validation split | 80% / 20% |
| Input size | 128 × 128 |

Training augmentation includes random horizontal flips, rotations, color jitter, and random affine transformations. The best validation-accuracy weights are saved to `models/tamper_model.pth`.

### 5.4 Fraud-risk calculation

**Implementation used by the Streamlit application:** `models/fraud_model.py`

The current application does not load a separately trained fraud-classification checkpoint. Instead, it uses the tamper confidence as its starting fraud score and adds a context-based adjustment.

The core calculation is:

```python
fraud_conf = tamper_conf_input

if damage_conf > 0.7 and severity_conf < 0.4:
    context_boost = 0.15
elif damage_conf > 0.6 and severity_conf < 0.5:
    context_boost = 0.10
else:
    context_boost = 0.0

fraud_conf = min(fraud_conf + context_boost, 1.0)
```

The score is mapped to a label:

| Fraud score | Label |
|---:|---|
| Below 0.50 | Low |
| 0.50 to below 0.70 | Medium |
| 0.70 to 1.00 | High |

The function returns:

```python
fraud_label, fraud_conf
```

The Streamlit app then applies one more rule: when the tamper label is `Authentic`, the fraud label is forced to `Low` and the score is capped at `0.25`.

**Important interpretation:** This is a heuristic risk score, not a calibrated probability that a claim is fraudulent. The displayed percentage should not be interpreted as a statistically validated fraud probability.

### 5.5 Other fraud-analysis utilities

The repository also contains two additional implementations. They are present in the source tree, but the Streamlit app's active pipeline calls `models/fraud_model.py`.

#### `models/fraud_inference.py`

This module computes a normalized ELA value and combines it with tamper confidence and damage/severity inconsistencies:

- `tamper_conf × 0.5`
- `min(ela_value × 10, 0.5)`
- An additional `0.2` for either of two configured damage/severity mismatch conditions
- Final score capped at `1.0`

Its labels are `Low` below `0.30`, `Medium` from `0.30` to below `0.70`, and `High` at `0.70` or above.

#### `utils/fraud_detection.py`

This utility provides:

- Average image hashing (`get_image_hash`)
- Hash comparison (`compare_hashes`)
- Mean pixel-difference ELA score (`error_level_analysis`)
- A separate weighted score helper (`fraud_score`)

These helpers are not called by the active `app/app.py` inference flow.

## 6. Complete inference workflow

When a user uploads an image, the application performs the following steps:

1. **Upload and save:** Streamlit accepts JPG, JPEG, or PNG and writes the uploaded bytes to `temp.jpg`.
2. **Metadata extraction:** `extract_metadata()` attempts to read EXIF data. The metadata is collected but is not currently shown in the dashboard or included in the final report.
3. **Damage classification:** the damage model predicts `Damaged` or `Whole`.
4. **Severity classification:** if the image is classified as `Damaged`, the severity model predicts `Minor`, `Moderate`, or `Major`. If it is `Whole`, severity is `None` and cost is `₹0`.
5. **Tamper classification:** the tamper model predicts `Authentic` or `Tampered`, followed by the confidence adjustment rules.
6. **Fraud-risk calculation:** the active fraud scoring function uses tamper confidence and the damage/severity context boost. The app applies its authentic-image cap afterward.
7. **Claim-confidence calculation:** the aggregator combines damage confidence, severity confidence, and the fraud score.
8. **Explainability generation:** the app creates an ELA image and a Grad-CAM-style overlay from the damage model.
9. **Dashboard rendering:** predictions, confidence values, cost band, fraud-risk label, overall claim confidence, ELA, heatmap, and a reasoning message are displayed.

### Claim-confidence formula

`utils/aggregator.py` calculates:

```python
claim_conf = (
    damage_conf * 0.4
    + severity_conf * 0.4
    + (1 - fraud_score) * 0.2
)
```

The returned value is rounded to two decimal places.

This is a configured weighted score. It is not a statistically calibrated probability of claim correctness. In the `Whole` path, severity confidence is set to `0.0`, so the same formula is still applied.

## 7. Dashboard outputs

The Streamlit dashboard displays the following output groups.

### 7.1 AI Analysis Summary

| Dashboard field | Example format | Meaning |
|---|---|---|
| Damage Type | `Damaged (94.0%)` | Predicted damage class and its confidence. |
| Severity | `Major (88.0%)` | Predicted severity and its confidence; `None` for a `Whole` result. |
| Estimated Cost | `₹30k+` | Fixed cost band associated with the severity class. |
| Tamper Status | `Authentic (90.0%)` | Tamper label and adjusted confidence-like score. |
| Fraud Risk | `Low (25%)` | Rule-based fraud-risk label and score. |
| Overall Claim Confidence | `82%` | Weighted aggregate score. |

The values in this table describe the display format only. They are not measured results from the included checkpoints.

### 7.2 Explainability View

The dashboard displays three images:

1. **Original Image** — the image uploaded by the user.
2. **Error Level Analysis (ELA)** — absolute pixel differences between the original image and a JPEG-recompressed copy, amplified for visibility.
3. **AI Focus Heatmap** — a Grad-CAM-style overlay generated from the final convolutional block (`layer4[-1]`) of the damage ResNet18.

The heatmap intensity slider controls the overlay blend factor from `0.0` to `1.0` (default `0.4`).

ELA and heatmaps are visual inspection aids. Neither one independently proves that an image is authentic, edited, or fraudulent.

### 7.3 AI Reasoning Summary

`utils/aggregator.py` builds a short text summary using the predicted severity, damage type, cost band, and fraud score.

Fraud-risk wording is selected as follows:

| Fraud score | Reasoning label | Message |
|---:|---|---|
| Below 0.30 | Low | Claim appears genuine. |
| 0.30 to below 0.70 | Moderate | Minor inconsistencies detected — may need manual review. |
| 0.70 or above | High | Possible image tampering or mismatch detected. |

This reasoning helper uses the word `Moderate` for its middle band, while the dashboard's fraud-risk function uses `Medium` for its middle label. The two labels are generated by separate pieces of code.

### 7.4 Structured report returned by the aggregator

`generate_final_report()` returns a Python dictionary with this structure:

```python
{
    "Damage Type": damage_type,
    "Severity": severity,
    "Estimated Cost Band": cost_band,
    "Fraud Probability": fraud_score,
    "Final Claim Confidence": confidence
}
```

The current app creates this dictionary but does not render it as a separate table or provide a download/export button.

### 7.5 Illustrative output example

The following is an example of the output structure, with **fictional values solely to demonstrate the format**:

```text
CLAIMEYE — ASSESSMENT RESULT

Damage Type:              Damaged
Damage Confidence:        0.94

Severity:                 Major
Severity Confidence:      0.88

Estimated Cost Band:       ₹30k+

Tamper Status:             Authentic
Tamper Confidence:         0.90

Fraud Risk:                Low
Fraud Score:               0.25

Overall Claim Confidence: 82%
```

For a `Whole` prediction, the damage pipeline returns:

```text
Damage Type:              Whole
Severity:                 None
Estimated Cost Band:       ₹0
Severity Confidence:      0.00
```

The final claim-confidence value is still calculated by the aggregator using the formula described above.

## 8. Installation and execution

### Prerequisites

- Python version compatible with the pinned PyTorch and Torchvision versions (Python 3.10 is a practical choice for this dependency set).
- `pip`
- Git, if cloning the repository
- The three model checkpoint files in `models/`

### Step 1 — Clone the repository

Replace the URL with the actual repository URL:

```bash
git clone <YOUR_REPOSITORY_URL>
cd IIIT-MEGATHON-main
```

If you already have the project ZIP, extract it and open a terminal in the extracted project root.

### Step 2 — Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Verify the model checkpoints

Make sure these files exist:

```text
models/damage_model.pth
models/severity_model.pth
models/tamper_model.pth
```

### Step 5 — Start the Streamlit application

Run this command from the project root:

```bash
streamlit run app/app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`). Open it in a browser, upload a vehicle image, and inspect the assessment.

### Accepted upload formats

- `.jpg`
- `.jpeg`
- `.png`

## 9. Training the models

### Severity model

The severity training script expects:

```text
data3a/
├── training/
│   ├── Minor/
│   ├── Moderate/
│   └── Major/
└── validation/
    ├── Minor/
    ├── Moderate/
    └── Major/
```

Run from the project root:

```bash
python models/train_model.py
```

The script saves the trained weights to:

```text
models/severity_model.pth
```

### Tamper model

The tamper training script expects:

```text
data2/
└── casia2/
    ├── Au/
    └── Tp/
```

Run from the project root:

```bash
python models/tamper_model.py
```

The script saves the trained weights to:

```text
models/tamper_model.pth
```

### Damage model

The archive contains `models/damage_model.pth` and the inference code that uses it, but it does **not** contain the damage-model training script or the corresponding dataset. Therefore, the exact training configuration and dataset split for this checkpoint cannot be established from the supplied source archive.

## 10. Important implementation notes

These are observations from the supplied code and are worth resolving before presenting the project as a production-ready assessment system.

1. **Tamper checkpoint key handling needs verification.** `tamper_model.py` defines the network with a nested `self.backbone`, so its saved state-dictionary keys are expected to include the `backbone.` prefix. Both tamper loading implementations remove that prefix before loading into a `TamperCNN` instance, whose keys also include `backbone.`. Since loading uses `strict=False`, this can leave the model's trained parameters unloaded without raising a hard error. Verify the checkpoint keys and fix the loader before trusting tamper predictions.
2. **The fraud score is heuristic.** `models/fraud_model.py` does not train or load a fraud classifier. Its score is derived from tamper confidence and fixed context boosts.
3. **There are two different fraud implementations.** `models/fraud_inference.py` and `utils/fraud_detection.py` contain additional ELA/hash-based logic, but the Streamlit app does not call them in its active pipeline.
4. **Claim confidence is a custom weighted score.** The 40% / 40% / 20% weighting is hard-coded. It has not been shown in this repository to be calibrated against real claim outcomes.
5. **Cost bands are fixed mappings.** They are selected from severity labels and are not generated by a repair-cost prediction model.
6. **The generated report is not exposed in the UI.** `app.py` creates the report dictionary, but does not display or export it.
7. **EXIF metadata is extracted but unused in the visible result.** The application collects metadata but does not show it or use it in the current fraud score.
8. **Class-index ordering must match training.** The inference code assumes fixed class-index mappings. Confirm the training folder/class order used to create each checkpoint.
9. **Dependency completeness should be checked.** `utils/fraud_detection.py` imports `imagehash`, but `ImageHash` is not listed in the supplied `requirements.txt`. This does not necessarily block the current Streamlit path because that utility is not imported by the app, but it will matter if the utility is used. Add `ImageHash` to the requirements if that module is part of the intended workflow.
10. **Run from the repository root.** Model paths are relative paths such as `models/damage_model.pth`; launching from another working directory can cause file-not-found errors.
11. **Uploaded images use a fixed temporary filename.** The app writes each upload to `temp.jpg`, and ELA generation writes `ela_temp.jpg`. This is acceptable for a simple single-user local demo but is unsafe for concurrent users or production deployment.

## 11. Limitations and responsible use

- Model accuracy, precision, recall, F1-score, confusion matrices, and validation results are not documented in the supplied archive. Do not claim numerical performance without evaluating the checkpoints on a held-out dataset.
- The severity and damage predictions depend on the datasets and class mappings used to train the supplied weights.
- The fraud score is a heuristic indicator, not a validated fraud probability.
- ELA can highlight recompression differences but can also be affected by normal image processing, resizing, and compression.
- A heatmap shows regions that influence a model prediction; it does not establish the physical cause or extent of vehicle damage.
- Cost bands are indicative hard-coded ranges and may not match actual repair costs, location, vehicle model, parts, labor, or insurer policy.
- A human reviewer should inspect the original evidence and supporting documents before making an insurance decision.

## 12. Team

**Team 198 — IIIT Megathon / CHUBB Hackathon 2025**

- Sreeshanth Reddy
- Vinay Shankar Adepu
---

*ClaimEye is an academic/hackathon prototype intended to demonstrate AI-assisted vehicle damage assessment, image authenticity analysis, and explainable model outputs.*
