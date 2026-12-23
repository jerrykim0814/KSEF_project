# A–H simulation code and sensitivity analysis

[Open the flowchart](A-H_Code_Flowchart.png) · [Read the two-page guide](A-H_Code_Guide.pdf)

## How the scripts fit together

Three scripts use the same model to compare immune surveillance strategies. One layer represents CTL alone, two represent CTL plus NK, and additional layers are hypothetical.

| Experiments | Script | Scenarios | Saved runs |
| --- | --- | ---: | ---: |
| A–C | [run_paper_experiments.py](run_paper_experiments.py) | 51 | 17,472 |
| D–G | [run_followup_experiments_DEFG.py](run_followup_experiments_DEFG.py) | 40 | 9,344 |
| H only | [run_followup_experiments_H.py](run_followup_experiments_H.py) with `--only H` | 12 | 1,536 |

All three scripts call `run_one()` in `run_paper_experiments.py`. It runs the [shared model](model/) for each scenario, layer count and replicate. The model records survival and six cost components. [paper_statistics.py](paper_statistics.py) compares the layer counts within each experiment.

[check_sensitivity.py](check_sensitivity.py) reads the saved records and calls [run_sensitivity.py](sensitivity/code/run_sensitivity.py). It recalculates fitness under 13 weight settings and checks the results against slide 12. The analysis uses 20,000 paired bootstrap draws for 11,349 comparisons.

## Reproduce the sensitivity results

The input data stay in the original AToH_Result folder. On the original Mac, double-click **Check_Sensitivity.command**. To run from a terminal, open this folder in a Python 3.12 environment and enter the following commands.

```sh
python3 -m pip install -r requirements.txt
python3 check_sensitivity.py
```

The script looks for `replicates_A_H.csv` and `scenarios_A_H.csv` together in `sensitivity/data/`, `data/`, or the original analysis folders under `~/Downloads/AToH_Result/`. If you move the data, use one of these commands with your own folder paths.

```sh
python3 check_sensitivity.py --data-dir /path/to/merged
python3 check_sensitivity.py --runs /path/to/ABC /path/to/DEFG /path/to/H
```

Each run writes to a new folder under `rerun/`. Start with `summary.json` for totals and `scenario_optima.csv` for the results by scenario. The English edition uses `label_en` in place of `label_kr` for translated weight labels. All numerical fields retain their original names.

## How to interpret the results

Of the 73 scenarios that tested at least three layers, none ranked three or more layers first by observed mean fitness in any setting. The simultaneous 95% confidence intervals ruled out those layers as the best option in 56 scenarios. In the other 17, at least one setting left them as candidates. Experiments E and H tested only one and two layers, so they do not contribute to the count of 73.
