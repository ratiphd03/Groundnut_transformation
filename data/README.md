# Data

The analysis reads one Excel workbook, which is **not** stored in this repository:

    data/Data_Counting_Raw_Calculation.xlsx    (sheet "10_All_cells")

## Data availability

The raw data are not publicly shared and are not included in this repository. The format below
documents the input the code expects.

## Expected format

Sheet `10_All_cells`, one row per trait x season x genotype, with these columns:

| Column     | Content                                                        |
|------------|----------------------------------------------------------------|
| `trait`    | `CTT`, `D2G` or `HKW`                                          |
| `year`     | season (2022-2025)                                             |
| `genotype` | RIL or parent identifier                                       |
| `rep1`     | value in replication 1                                         |
| `rep2`     | value in replication 2                                         |
| `rep3`     | value in replication 3 (used only with `--reps 123`)          |

Notes taken from the code:

- HKW values of 0 (2023 season) are treated as missing.
- D2G has one value per genotype x season; the code takes the value from the first replicate column.
