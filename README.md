# Mirrorbeat: duplicates in the heart disease dataset

A popular heart disease file makes models look almost perfect. This shows why they are not.

![Accuracy with repeated patients and with each patient once](inflated-scores.png)

Read the [case study](https://sheikhabdullah-dev.github.io/work/mirrorbeat/).

## What it found

The file has 1,025 rows but only **302 different patients**. The rest are exact copies, so a model is often tested on someone it has already seen.

| Model | With copies | Each patient once |
|---|---|---|
| Random forest | 99.5% | 82.0% |
| Nearest neighbour | 99.3% | 75.4% |
| Decision tree | 99.2% | 73.1% |
| Support vector machine | 92.3% | 82.0% |
| Logistic regression | 84.8% | **82.9%** |
| Naive Bayes | 84.4% | 75.1% |

The models that memorise best gained most from the copies. Without them, the simplest model comes first, though the top three are too close to separate.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python mirrorbeat.py
```

## Test it

```bash
python -m unittest
```

## Limits

302 patients is a small group. This is a lesson about data, not a medical tool.

## Data credit

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The file used here is a changed copy: some values are recoded and rows are repeated, which is the subject of this project.
