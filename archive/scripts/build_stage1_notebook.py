#!/usr/bin/env python
"""Create the editable Stage 1 analysis notebook."""

from pathlib import Path

import nbformat as nbf

from stage1.config import PROJECT_ROOT

nb = nbf.v4.new_notebook()
nb["metadata"]["kernelspec"] = {
    "display_name": "Python (azr)", "language": "python", "name": "azr",
}
nb["cells"] = [
    nbf.v4.new_markdown_cell(
        "# Stage 1: discovery problems and divergence tokens\n\n"
        "This notebook reads immutable JSONL/CSV outputs produced by the Stage 1 scripts. "
        "It does not load or generate from the held-out split."
    ),
    nbf.v4.new_code_cell(
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import Image, display\n\n"
        "PROJECT = Path.cwd().parent if Path.cwd().name == 'reports' else Path.cwd()\n"
        "OUT = PROJECT / 'outputs' / 'stage1'\n"
        "FIG = PROJECT / 'reports' / 'figures'"
    ),
    nbf.v4.new_markdown_cell("## Step 0: checkpoint weight changes"),
    nbf.v4.new_code_cell(
        "weight = pd.read_csv(OUT / 'weight_diff.csv')\n"
        "weight[weight.granularity == 'tensor'].groupby('candidate').rel_frob.describe()"
    ),
    nbf.v4.new_code_cell(
        "for model in ['azr', 'acecoder']:\n"
        "    display(Image(filename=OUT / f'weight_diff_{model}_heatmap.png'))"
    ),
    nbf.v4.new_markdown_cell("## Step 1: published-number reproduction"),
    nbf.v4.new_code_cell("pd.read_csv(OUT / 'repro_table.csv')"),
    nbf.v4.new_markdown_cell("## Step 2: sampled success probabilities"),
    nbf.v4.new_code_cell(
        "performance = pd.read_csv(OUT / 'sampling_performance.csv')\n"
        "performance"
    ),
    nbf.v4.new_code_cell(
        "phat = pd.read_csv(OUT / 'phat.csv')\n"
        "phat.describe()"
    ),
    nbf.v4.new_code_cell(
        "display(Image(filename=FIG / 'all_delta_base_histograms.png'))\n"
        "display(Image(filename=FIG / 'clean_delta_base_histograms.png'))\n"
        "display(Image(filename=FIG / 'all_delta_ace_histograms.png'))\n"
        "display(Image(filename=FIG / 'clean_delta_ace_histograms.png'))\n"
        "display(Image(filename=FIG / 'phat_base_vs_azr.png'))\n"
    ),
    nbf.v4.new_code_cell("pd.read_csv(OUT / 'delta_threshold_counts.csv')"),
    nbf.v4.new_markdown_cell(
        "Stop here and choose the cutoff before running `scripts/select_discovery.py`."
    ),
]

destination = PROJECT_ROOT / "reports" / "stage1_analysis.ipynb"
destination.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, destination)
print(destination)
