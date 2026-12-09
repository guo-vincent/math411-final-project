# math411-final-project

Monte Carlo simulation and figures for the MATH 411 final project, *Kelly Criterion and Risk of Ruin*.

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   `requirements.txt` lists:

   ```
   numpy
   scipy
   matplotlib
   ```

## Usage

| Script | What it does | Output |
|---|---|---|
| `kelly_simulation.py` | Runs the simulation and prints the statistics behind the report's tables | Console tables and `results.csv` |
| `kelly_visualization.py` | Generates the report's figures | PNGs in `kelly_figures/` |

```bash
python kelly_simulation.py
python kelly_visualization.py
```

Both scripts use a fixed random seed (42), so each run gives the same results. Parameters (win probability, horizon, ruin threshold and so on) are set at the top of each script.

`kelly_visualization.py` opens figure windows after saving them. To skip this, set `SHOW =