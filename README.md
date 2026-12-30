# Progressive low-fidelity evaluation for Random Forest hyperparameter tuning: code and data

Repository: https://github.com/andrehasudunganlubis-uma/plf-rf-tuning   License: MIT

## Environment used for the reported results
- Python 3.12.7, macOS-26.2-arm64-arm-64bit, arm64
- Packages: see `requirements.txt`
- Master seed: 2026; final runs: 1–10 (run 0 was a pilot used only to set the search space)

## Datasets (not redistributed; downloaded at run time)
- Adult: OpenML "adult", version 2 (ID 1590), https://www.openml.org/d/1590
- Covertype: scikit-learn `fetch_covtype`; original source https://archive.ics.uci.edu/dataset/31/covertype
- HIGGS: OpenML ID 23512 (subset used in this study), https://www.openml.org/d/23512
The main experiments use a stratified subsample of at most 30,000 rows per dataset, drawn with a fixed seed. The data-size experiment also uses 100,000 Covertype rows.

## How to reproduce
1. `pip install -r requirements.txt`
2. Run the notebook cells in this order: 1, 2, 3, 4, 5, 4B, 5b, 6, 6b, 7 (experiments; results are saved per method and
   the run loop resumes where it stopped), then 8 (statistics), 9 (figures), 10 (scheme / graphical abstract),
   11 (Tables 1-3) and 13 (Table 4).
3. To redo only the analysis from the shipped CSV files: run cell 1, set `RESULTS_CSV = RESULTS_DIR / "results_long.csv"`, then cells 8-11 and 13.

## Contents
- `code/` notebook and script; `results/` raw per-run results, convergence histories, analysis tables;
  `figures/` manuscript figures; `tables/` manuscript tables.

## Notes
- Wall-clock times depend on hardware and thermal state; `cost_units` is the machine-independent cost proxy.
- Seeds, splits and search spaces are fixed in `results/config.json` and the notebook configuration cell.