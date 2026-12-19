# HEA Phase Prediction

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_pipeline.py
```

All seeds and hyperparameters are in `config.py`.

## Outputs

| Manuscript | File |
|---|---|
| Table 1 | `outputs/tables/table1_model_performance.csv` |
| Table 2 | `outputs/tables/table2_per_class_rf_smote.csv` |
| Figure 1 | `outputs/figures/fig1_model_comparison.png` |
| Figure 2 | `outputs/figures/fig2_smote_impact.png` |
| Figure 3 | `outputs/figures/fig3_confusion_matrices.png` |
| Figure 4 | `outputs/figures/fig4_per_class_rf_smote.png` |

## Data

See `data/README.md` (Machaka et al. 2021, CC BY 4.0).

## License

Code: MIT (`LICENSE`).
