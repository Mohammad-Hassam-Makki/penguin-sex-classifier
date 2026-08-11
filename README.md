# Penguin Sex Classification

Predicting the biological sex of a penguin from physical measurements using Logistic Regression.

## Problem

Male and female penguins of the same species often look nearly identical in the field, making sex hard to determine visually. This project builds a classifier that predicts sex from bill length, bill depth, flipper length, body mass, species, and island — using the [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) dataset.

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.90 |
| Precision | 0.87 |
| Recall | 0.90 |
| F1 Score | 0.89 |

**Confusion Matrix**

|  | Predicted Female | Predicted Male |
|---|---|---|
| **Actual Female** | 33 | 4 |
| **Actual Male** | 3 | 27 |

## Key Findings

- **Bill depth and bill length are the strongest predictors** — males consistently have deeper, longer bills than females within every species.
- **Species matters even after controlling for size** — `species_Chinstrap` has the largest-magnitude coefficient in the model (-1.62). Chinstrap penguins have the *smallest* male/female body-mass gap of the three species (≈412g, vs ≈675g for Adelie and ≈805g for Gentoo), so raw body measurements are a weaker signal for this species — the model compensates by leaning more heavily on species identity itself.
- **Feature engineering was validated, not assumed.** Two engineered features (`bill_ratio`, `size_index`) were tested against the target and found to add no real signal — both were confirmed to be redundant with columns already in the model (a form of multicollinearity), and removing them produced identical model performance. Two other engineered features (`body_mass_relative`, `body_mass_per_flipper`) were kept after confirming a clear separation by sex.

## Methodology

1. **EDA** — examined each numerical feature by species and sex using grouped means and box plots, since a naive dataset-wide view hides patterns that only appear within species.
2. **Missing values** — feature columns filled with the species-level median. Rows with a **missing target** (`sex`) were dropped rather than imputed, to avoid training/evaluating on fabricated labels.
3. **Outliers** — a global IQR check found zero outliers, which was misleading given the dataset mixes three species with different natural size ranges. Re-running IQR **within each species** surfaced the real (small) number of outliers. Decision: kept all of them, since they reflect genuine biological variation rather than data errors.
4. **Feature engineering** — created features expressing relative size and body density, and explicitly validated each one against the target before keeping it.
5. **Encoding** — one-hot encoding (`drop_first=True`) for `species` and `island`, since neither has a meaningful numeric order.
6. **Scaling** — `StandardScaler` fit only on the training set to avoid data leakage into the test set.
7. **Model** — Logistic Regression, evaluated with accuracy, precision, recall, F1, and a confusion matrix — not accuracy alone, since the cost of a false positive vs. false negative depends on the downstream use case (e.g. a study requiring only female penguins would prioritize precision on the female class).

## Project Structure

```
penguin-sex-classifier/
├── penguin_sex_classifier.py   # full pipeline, end to end
├── images/                     # EDA plots
├── requirements.txt
└── README.md
```

## Running It

```bash
pip install -r requirements.txt
python penguin_sex_classifier.py
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn
