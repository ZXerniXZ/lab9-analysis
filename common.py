"""Helpers shared by all the analysis scripts: reading the Capstone CSV exports,
picking a column, a linear fit with errors, and the plot style."""

import csv
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "data"
FIG = "figures"
G = 9.81

BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED = "#d64545"
COLORS = [BLUE, ORANGE, GREEN, YELLOW]
MARKERS = ["o", "s", "^", "D"]
DARK, GREY, LIGHT = "#1f1f1f", "#5f5f5f", "#e6e6e6"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GREY,
        "axes.labelcolor": DARK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    }
)


def num(x):
    try:
        return float(x.replace(",", "."))
    except ValueError:
        return np.nan


def load(n):
    with open(f"{DATA}/run{n:02d}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter=";"))
    header = rows[0]
    table = np.array(
        [[num(x) for x in r] + [np.nan] * (len(header) - len(r)) for r in rows[1:]]
    )
    return header, table


def column(run, name):
    header, table = run
    last = max(int(k) for h in header for k in re.findall(r"Run #(\d+)", h))
    for i, h in enumerate(header):
        if f"Run #{last}" in h and name in h:
            t_col = max(j for j in range(i + 1) if header[j].startswith("Time"))
            t, x = table[:, t_col], table[:, i]
            ok = ~np.isnan(x)
            return t[ok], x[ok]
    raise KeyError(name)


def fit_line(x, y):
    (m, q), cov = np.polyfit(x, y, 1, cov=True)
    return m, q, np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])


def mean_err(values):
    values = np.asarray(values)
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf")
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)
