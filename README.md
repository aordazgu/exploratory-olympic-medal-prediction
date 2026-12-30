# Predicting Olympic Medal Outcomes

**Python · pandas · scikit-learn · Classification · Model validation**

Can athlete characteristics predict a medal as well as the sport, year, season and delegation? And how much of that predictive power holds up in later Games?

## Key findings

Competition context outperformed athlete traits across all three evaluations. Its **F1 fell from 0.453 on a random split to 0.356 on later Games**. Separating athletes across training and test sets barely changed the context model's score.

![Context beats athlete traits in all three splits. Its F1 falls from 0.453 on a random split to 0.356 on later Games.](images/results.svg)

## Data and methods

[120 Years of Olympic History](https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results) covers 271,116 athlete-event records from 1896 through 2016. Each row represents one athlete in one event. A medal of any color counts as a positive. Team results can appear across multiple rows.

The [validation script](scripts/validate.py) compares two class-balanced decision trees using identical settings. One uses age, height, weight and sex. The other uses National Olympic Committee (NOC), season, sport and year. Each model learns missing-value replacements and categorical encodings from its training data. Predicting a medal for every entry supplies a simple positive-class F1 baseline.

- **Random** holds out a stratified 20% of rows.
- **New athletes** holds out 20% of athlete IDs with no overlap.
- **Later Games** trains through 2010 and tests on 2012, 2014 and 2016.

## Results

The random test set contained 54,224 entries and the new-athlete test set contained 54,135. Predicting a medal for everyone scored 0.256 and 0.257 F1 on those splits. On the later Games, that baseline scored 0.253, slightly above the athlete-only model's 0.250.

Only 4,561 of the 31,499 later entries won medals (14.5%). The context tree identified 2,055 of them, with 29.4% precision and 45.1% recall.

| Later Games | Predicted medal | Predicted no medal |
|---|---:|---:|
| Medal | 2,055 | 2,506 |
| No medal | 4,932 | 22,006 |

[Full metrics](results/validation.csv) · [Context feature importance](results/importance.csv)

The largest shares of the chronological tree's impurity reduction came from NOC (44.7%) and sport (32.7%). Features with many categories have more opportunities to split the tree. These shares do not measure causal effects.

### Original exploratory analysis

The [original notebook outputs](https://github.com/aordazgu/exploratory-olympic-medal-prediction/tree/9afa890383adf365587e75ab8658291bc2ab9f8a) use five-fold tuning, a random holdout and more detailed athletics categories. Their results differ from the fixed-settings comparison above.

| Model | Athlete F1 | Context F1 |
|---|---:|---:|
| Logistic regression | 0.266 | 0.389 |
| Decision tree | 0.284 | 0.448 |

The sport-specific models improved F1 for rowing (0.516 to 0.616) and fencing (0.425 to 0.550). These examples come from the historical split.

## Interpretation and limitations

For forecasting, the later-Games split is the most relevant test here. The athlete-only tree fell slightly below the simple baseline on that split. Rankings, recent event performance and injuries could help distinguish athletes competing in the same sport. The tree settings draw on earlier exploratory work with this dataset, so an entirely new Games would provide a stronger independent test.

## Reproduce the analysis

The [data archives](data/) are included. Run from the project root using Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/validate.py
```

The script checks split integrity and confusion totals, then writes both CSVs in [results](results/). For the longer exploratory grid searches, start `jupyter lab` and open [01 · Medal prediction](notebooks/01_medal_prediction.ipynb) or [02 · Feature comparison](notebooks/02_feature_comparison.ipynb). Both notebooks read the local ZIP independently.

To redraw the paired dot plot with Matplotlib, install the dependencies in `requirements.txt` and run [`python scripts/plot_results.py`](scripts/plot_results.py). The script reads the saved scores in `results/validation.csv`.

## Project background

Cal Poly SLO · DATA 301 · Arturo Ordaz-Gutiérrez, Lucas Summers and Jesus Avalos.

[Project poster](reports/project_poster.pdf) · [Data context](reports/data_context.pdf)
