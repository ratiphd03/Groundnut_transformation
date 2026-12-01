# Code S1: Data transformation methods for non-normal agronomic traits in groundnut

Analysis and figure code for the article:

> Chunletia, R. S., Mondal, S., & Badigannavar, A. M. (2026). Evaluation of Data Transformation Methods for Non-Normally Distributed
> Agronomic Traits in Groundnut (*Arachis hypogaea* L.). *[Journal]*, [volume]([issue]), [pages].
> https://doi.org/[DOI]

If you use this code, please cite the article (see `CITATION.cff`).

## What the code does

Four power transformations (log, square-root, Box-Cox, Yeo-Johnson) are compared with the raw scale
for three traits of a 160-line groundnut RIL population (TG 51 x TG 22 plus both parents; summer
seasons 2022-2025, two replications):

- **CTT**: cumulative thermal time to 100% flowering
- **D2G**: days to 50% germination (seed dormancy)
- **HKW**: hundred-kernel weight

For each trait and transformation the code fits linear mixed models (REML for variance components,
broad-sense heritability, likelihood-ratio tests and BLUPs; ML with Jacobian correction for
-2logL, AIC and BIC), computes normality diagnostics, compares genotype rankings with the raw-scale
BLUPs, and builds the six-criterion composite index. Full model details are in the docstring of
`code/Code_S1_transformation_reml.py`.

## Repository layout

```
.
├── code/
│   ├── Code_S1_transformation_reml.py   # main analysis (tables)
│   ├── export_arrays.py                 # saves per-observation arrays for the figures
│   └── Code_S1_figures.py               # Figures 1-5 and S1-S3
├── data/
│   └── README.md                        # data availability (raw data not shared) and input format
├── results/                             # created by step 1 (not tracked)
├── figures/                             # created by step 3 (not tracked)
├── requirements.txt                     # pip dependencies
├── environment.yml                      # conda environment (alternative to pip)
├── CITATION.cff
├── LICENSE
└── README.md
```

## Requirements

Python 3.9 or newer with numpy, scipy, pandas, scikit-learn, openpyxl and matplotlib.

With pip:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate groundnut-transformation
```

## How to run

The raw data are not included in this repository (see `data/README.md`). With a workbook in the
expected format at `data/Data_Counting_Raw_Calculation.xlsx`, run from the repository root:

```bash
# 1. Analysis: writes the result tables to results/
python code/Code_S1_transformation_reml.py --data data/Data_Counting_Raw_Calculation.xlsx --out results/

# 2. Per-observation arrays needed by the figure script
python code/export_arrays.py data/Data_Counting_Raw_Calculation.xlsx results/arrays.pkl

# 3. Figures: writes JPG and PDF files to figures/
python code/Code_S1_figures.py --results results/ --out figures/
```

Option for step 1: `--reps 123` uses all three replicate columns for CTT and HKW (default `12`).

## Outputs

| File (in `results/`)              | Content                                                                  |
|-----------------------------------|--------------------------------------------------------------------------|
| `results_main.csv`                | Variance components, H2, LRT, ML fit statistics, normality diagnostics, Spearman and top-20 overlap for every trait x transformation |
| `table2_composite.csv`            | Composite index (Table 2)                                                |
| `tableS7_index_sensitivity.csv`   | Composite index under alternative definitions                            |
| `arcsine_reference.csv`           | Arcsine reference values for CTT and HKW (Table S2 footnote)             |
| `tableS8_hkw_zeros.csv`           | HKW sensitivity to the 2023 zero records                                 |
| `arrays.pkl`                      | Per-observation arrays used by the figure script                         |

The figure script writes `Fig 1` to `Fig 5` and `Fig S1` to `Fig S3` as `.jpg` (600 dpi) and `.pdf`.

## Data availability

The raw data are not publicly shared and are not included in this repository. The expected input
format is described in `data/README.md`.

## License

The code is released under the MIT License (see `LICENSE`).

## Contact

[Corresponding author name], Homi Bhabha National Institute (HBNI); Bhabha Atomic Research Centre (BARC), Mumbai, India, [email]
