# Portfolio Analysis and PD Model Performance Evaluation

This project provides a comprehensive analysis of portfolio characteristics, data quality assessment, and PD (Probability of Default) model performance evaluation across 2022-2024.

## Overview

The analysis evaluates:
- **Portfolio Consistency**: Trends in portfolio size, client demographics, and loan performance indicators over time
- **Data Quality**: Assessment of data completeness, consistency, and accuracy including duplicate detection and missing value analysis
- **PD Model Performance**: Evaluation of model discrimination, calibration, risk differentiation, and stability over time

## Project Structure

```
SEB_JrQaA_task/
├── Analysis_quant_jra_task_greta_prekeriene.ipynb  # Main analysis notebook
├── helpers.py                                      # Reusable functions for analysis and plotting
├── requirements.txt                                 # Python dependencies
├── README.md                                        # This file
└── Data/                                           # Data files directory
    ├── dat_arrangement.csv
    ├── dat_obligor.csv
    ├── dat_scoring.csv
    ├── par_model.csv
    └── par_pools.csv
```

## Installation

1. Clone or download this repository
2. Install required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Open the Jupyter notebook:
```bash
jupyter notebook Analysis_quant_jra_task_greta_prekeriene.ipynb
```

2. Ensure data files are in the `Data/` directory

3. Run all cells to execute the complete analysis

## Key Features

### Data Quality Assessment
- Primary key integrity checks
- Duplicate record detection and removal
- Missing value analysis
- Outlier detection
- PD replication verification

### Portfolio Analysis
- Portfolio size and composition trends
- Client demographics (age, education) over time
- Loan performance indicators (debt ratio, DPD, M_LAST_DPD)
- Default rate analysis
- New client cohort tracking

### Model Performance Evaluation
- Calibration plots (predicted vs observed default rates)
- ROC curves and AUC calculation
- Risk differentiation by age, education, and DPD buckets
- Model stability analysis over time

## Helper Functions

The `helpers.py` module contains reusable functions for:
- Statistical calculations by year
- Trend plotting
- Portfolio metrics visualization
- PD replication
- Calibration and ROC curve plotting
- Violin plots for numeric features
- Risk differentiation analysis
- AUC time series analysis

## Key Findings

- **Portfolio Quality**: Improved education levels (+6.5 pp tertiary), reduced debt ratios (-17.5%), and 64.2% reduction in default rates
- **Model Performance**: Overall AUC of 0.82 (good discrimination) but high variability (0.69 to 0.99) across years
- **Risk Indicators**: DPD is the strongest predictor - contracts with DPD >0 show 99-100% default rates

## Requirements

- Python 3.8+
- Jupyter Notebook
- See `requirements.txt` for full package list

## Author

Greta Prekeriene


