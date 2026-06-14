# Experiment Notebooks

## Contents

```
Experiment1_Conference/
  00_eda.ipynb ... 10_imbalance_ablation.ipynb   the experiment, stage by stage
  src/            the project library imported by every notebook
  data/           inputs  (raw/Students_Performance_data_set.xlsx, splits/splits.pkl)
  outputs/        results (tables/, figures/, hpo/, models/, results/, calibration/)
  requirements.txt
```

The notebooks live at the top level of this folder (there is no separate
`notebooks/` subdirectory); the path-resolution snippet below also supports the
alternative layout where they sit inside a `notebooks/` folder.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab        # or: jupyter notebook
```

## How paths resolve

The first cell of every notebook sets:

```python
ROOT = Path.cwd()
if ROOT.name != 'notebooks' and (ROOT / 'notebooks' / 'src').exists():
    ROOT = ROOT / 'notebooks'
sys.path.insert(0, str(ROOT))   # import the bundled src/
DATA = ROOT / 'data'            # read inputs here
OUT  = ROOT / 'outputs'         # write results here
```

So it works whether you open the notebooks from inside this folder or from a
parent that still contains it. `DATA` and `OUT` always point inside this folder.

## Run order

The stages depend on each other; run them in numeric order:

`00 -> 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 -> 10`

- `01` rebuilds `data/splits/splits.pkl` from `data/raw/`.
- `02` is the heavy one: Optuna tuning, about 2 hours (CatBoost dominates). Its
  results are deterministic (seed 42), so `best_params_*.json` reproduce exactly.
- `03`-`10` read `best_params_*.json` and the artifacts written by earlier stages.

Every notebook writes its tables (`.csv/.md/.tex`) and figures (`.png/.pdf`) into
`outputs/`.

## Data source

`data/raw/Students_Performance_data_set.xlsx` is the publicly released student
survey from the Mendeley Data repository and is redistributed here only for
reproduction. The dataset remains under its original Mendeley license; please
cite the original authors when using it.

## License

The code in this repository is released under the MIT License (see `LICENSE`).
The bundled dataset is excluded from this license and stays under its original
Mendeley terms.
