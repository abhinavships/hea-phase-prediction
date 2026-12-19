# HEA Phase Prediction

## Steps to run

Requires Python 3.9 or newer. The dataset is already included in `data/`.

1. Clone the repository:

   ```bash
   git clone https://github.com/abhinavships/hea-phase-prediction.git
   cd hea-phase-prediction
   ```

2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. macOS only: install the OpenMP runtime that XGBoost needs:

   ```bash
   brew install libomp
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run the pipeline:

   ```bash
   python run_pipeline.py
   ```

This prints the results and regenerates every table and figure in `outputs/`, overwriting the existing files.

All seeds and hyperparameters are in `config.py`. Results can differ slightly between package versions; the tested versions are listed in `requirements.txt`.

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
