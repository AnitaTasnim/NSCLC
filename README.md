# NSCLC classification from RNA expression

Binary classification of non-small cell lung cancer (NSCLC) against controls, using 633 samples and 28,089 genes (402 positive, 231 negative).

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m nsclc --data data/final_dataset.csv
```

The input is a CSV with one row per sample, a `Sample_Names` column, a 0/1 `disease` column, and one column per gene. The dataset is not included in this repository.

## Method

1. Drop constant genes, standardise, and keep the top *k* genes by ANOVA F-score.
2. Oversample the minority class.
3. Compare logistic regression, a linear SVM and a random forest.
4. Score with 5-fold stratified cross-validation, repeated 5 times.

Steps 1 and 2 are fitted inside each training fold. A test checks that random data scores at chance level.

## Note on the original notebook

The 2023 notebook oversampled the minority class **before** the train/test split, so copies of the same sample could land on both sides. Its scores (about 94–98% test accuracy) are therefore optimistic and should not be quoted. The package in `src/` corrects this.

## Limitations

- No external validation cohort.
- Batch effects between source studies are not modelled. If samples come from several studies, split by study.
- Research code only, not for clinical use.

## Project history

- **November 2023:** first notebook comparing classifiers.
- **January 2027:** leakage-safe pipeline with tests.
