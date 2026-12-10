# AnalyticsCapstone

Predicting startup success and failure using funding velocity, timing, and survival analysis on Crunchbase data.

Companies are classified into four outcomes — operating, acquired, closed, or IPO. The analysis of
record is `notebooks/main.ipynb`, which runs top to bottom from a restarted kernel.

## Running it

```bash
pip install -r requirements.txt
jupyter lab notebooks/main.ipynb
```

Trained models are not committed (`models/*.pkl` is gitignored — the largest exceeds 390 MB).
Running the notebook regenerates them.

## Project Organization

```
├── Makefile           <- Convenience commands: requirements, lint, format, clean
├── README.md
├── pyproject.toml     <- Package metadata and tool configuration
├── requirements.txt
│
├── data
│   └── raw            <- The original, immutable Crunchbase dataset
│
├── models             <- Serialized models and predictions
│                         (*.pkl gitignored; prediction CSVs tracked)
│
├── notebooks
│   └── main.ipynb     <- The analysis of record
│
├── reports            <- Written reports, figures, and result tables
│
└── analytics_capstone <- Source code for use in this project.
    │
    ├── __init__.py            <- Makes analytics_capstone a Python module
    ├── config.py              <- Project paths and logging configuration
    ├── pipeline.py            <- Raw CSV -> modeling dataset and feature space
    │
    └── modeling
        ├── __init__.py
        └── deploy.py          <- Bundle loading and group-adjusted scoring
```

--------
