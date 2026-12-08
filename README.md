# Machine Learning Model Evaluation

**Project by Khalid**

Four Python case studies in choosing an evaluation metric for the task: regression, classification, clustering, and anomaly detection.

![Two K-means fits compared in the same PCA coordinates and scored in the same standardized feature space](results/clustering.png)

## What the code evaluates

| Task | Experiment | Measures |
| --- | --- | --- |
| Regression | Linear regression versus a mean-prediction baseline | Holdout R² and RMSE |
| Classification | Depth-limited decision tree versus a majority-class baseline | Holdout accuracy and balanced accuracy |
| Clustering | K-means fit on standardized features versus K-means fit on two PCA components | Silhouette score computed in the same standardized feature space |
| Anomaly detection | One-component PCA fitted on normal examples; reconstruction error ranks held-out anomalies | Average precision and positive prevalence |

See the [generated metrics](results/synthetic_metrics.json). In the clustering example, both fits are visualized in the same two-dimensional projection. Scoring uses the same five-dimensional standardized data for both cluster assignments. The clustering scores describe this sample and do not measure holdout generalization.

## Selected results from the course presentation

| Example | Reported result |
| --- | --- |
| Coffee price from weight | R² 0.97; RMSE 4.60 |
| Property price from bedroom count | R² 0.14 |
| Math pass/fail decision tree | 80% accuracy |
| Customer membership decision tree | 52% accuracy |

These values come from the source presentation. The original data and model code were unavailable, so the runnable examples use new synthetic datasets and do not recreate the reported scores. RMSE depends on the target scale. SSE comparisons are also sensitive to scaling and to dimensionality changes such as PCA. Each task answers a different question, so the portfolio reports the metrics by task.

## Run locally

Tested on Python 3.12. The script generates its own data with fixed seeds.

```bash
python -m pip install -r requirements.txt
python benchmark.py
```

The script writes the figure and JSON under `results/`.

## Reference

[Scikit-learn model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)
