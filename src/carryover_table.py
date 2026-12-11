"""Supplementary Table S6: carry-over from the haematocrit into the HPO fraction.

Reviewer 2, point 4 of the Scientific Reports review asked how many platelets the
HPO method recovers. Recovery was not measured, but it can be estimated from the
existing concentrations, since the haematocrit and HPO fractions of a participant
come from the same haematocrit and were acquired on the same instrument:

    carry-over (%) = 100 * C_HPO / (C_Hct * 1000 / 4)

C is the IFC concentration in objects per uL of acquired suspension. The factor
1000 is the dilution of the haematocrit for IFC and 4 the dilution of the
haematocrit in the 1:1:2 HPO mixture. The antibody volumes dilute both fractions
by 1.45 (29/20 and 58/40), so they cancel. The recovered volume of the HPO
fraction was not measured, so carry-over is an upper bound on recovery under the
recorded dilutions.

Carry-over is computed per participant and then summarised as the median [IQR]
per cohort, as everywhere else in the paper: a ratio of cohort medians is not the
median of the per-participant ratios. The cohorts are compared with the two-sided
Mann-Whitney U test and Cliff's delta, BH corrected across the three populations.

    uv run src/carryover_table.py   # after main.py; writes output/carryover_table.tex

The table wraps its caption and body in \\revtextii (Reviewer 2 colour), which the paper defines to mark
revised text; \\providecommand keeps the file usable without it.
"""

# %% Imports

import numpy as np
import pandas as pd
from scipy import stats

import utils

ENDPOINTS_CSV = utils.ROOT / "output" / "endpoints_per_donor.csv"
TEX_OUT = utils.ROOT / "output" / "carryover_table.tex"

# %% Config

#: Dilution of the haematocrit for IFC, and of the haematocrit in the HPO mixture.
HCT_DILUTION = 1000
HPO_MIXTURE_DILUTION = 4

POPULATIONS = ["platelet", "rbc", "aggregate"]
LABELS = {"platelet": "Platelet", "rbc": "\\gls{rbc}", "aggregate": "Aggregate"}
IQR = (0.25, 0.75)
LABEL = "tab:carryover"

CAPTION = (
    "\\textbf{Estimated carry-over of platelets, \\glspl{rbc} and aggregates from the "
    "haematocrit into the \\gls{hpo} fraction.} "
    "Both fractions were prepared from the same haematocrit of each participant and "
    "acquired by \\gls{ifc}. "
    "Carry-over is the \\gls{hpo} concentration as a percentage of the concentration "
    "expected if every haematocrit cell remained in the \\gls{hpo} mixture. "
    "Per participant, carry-over $= 100\\,C_\\text{HPO} / (C_\\text{Hct} \\times "
    f"{HCT_DILUTION}/{HPO_MIXTURE_DILUTION})$, "
    "where $C$ is the concentration in objects per \\si{\\micro\\litre}. "
    f"The factor {HCT_DILUTION} is the dilution of the haematocrit for \\gls{{ifc}}. "
    f"The factor {HPO_MIXTURE_DILUTION} is the dilution of the haematocrit in the "
    "$1{:}1{:}2$ \\gls{hpo} mixture. "
    "The antibody volumes dilute both fractions by the same factor of $1.45$, which "
    "cancels. "
    "Entries are the median [\\gls{iqr}] over participants. "
    "The ratio is the Long COVID median divided by the control median. "
    "A positive Cliff's $\\delta$ indicates higher carry-over in the Long COVID cohort. "
    "$p_\\text{BH}$ is \\gls{bh} corrected across the three populations. "
    "The recovered volume of the \\gls{hpo} fraction was not measured. "
    "Carry-over is therefore an upper bound on recovery. "
    "The estimate assumes that the recorded dilutions are exact. "
    "It also assumes that the \\gls{ifc} volume measurement is equally accurate in "
    "both fractions."
)

# %% Per-participant carry-over

endpoints = pd.read_csv(ENDPOINTS_CSV)
conc = endpoints.pivot_table(
    index=["cohort", "donor", "population"], columns="method", values="obj_per_uL"
).reset_index()
conc["carry_pct"] = (
    100
    * conc["new_method"]
    / (conc["normal_method"] * HCT_DILUTION / HPO_MIXTURE_DILUTION)
)


def cliffs_delta(control: np.ndarray, pasc: np.ndarray) -> float:
    """As in main.py: positive when PASC exceeds control more often than the reverse."""
    higher = np.sum(pasc[:, None] > control[None, :])
    lower = np.sum(pasc[:, None] < control[None, :])
    return (higher - lower) / (control.size * pasc.size)


rows = []
for population in POPULATIONS:
    group = conc[conc["population"] == population]
    control = group.loc[group["cohort"] == "control", "carry_pct"].to_numpy()
    pasc = group.loc[group["cohort"] == "pasc", "carry_pct"].to_numpy()
    rows.append(
        {
            "population": population,
            "n_control": control.size,
            "n_pasc": pasc.size,
            "control": control,
            "pasc": pasc,
            "ratio": np.median(pasc) / np.median(control),
            "delta": cliffs_delta(control, pasc),
            "p": stats.mannwhitneyu(control, pasc, alternative="two-sided").pvalue,
        }
    )
table = pd.DataFrame(rows)
table["p_bh"] = stats.false_discovery_control(table["p"], method="bh")

# %% Print, for the text


def summary(values: np.ndarray) -> str:
    low, high = np.quantile(values, IQR)
    return f"{np.median(values):#.2g} [{low:#.2g}, {high:#.2g}]"


for row in table.itertuples():
    print(
        f"{row.population:9s} control {summary(row.control):22s} "
        f"LC {summary(row.pasc):22s} ratio {row.ratio:.1f} "
        f"delta {row.delta:+.2f} p {row.p:.4f} p_BH {row.p_bh:.3f}"
    )

# %% LaTeX


def cell(values: np.ndarray) -> str:
    low, high = np.quantile(values, IQR)
    return f"\\num{{{np.median(values):#.2g}}} [\\num{{{low:#.2g}}}, \\num{{{high:#.2g}}}]"


def p_cell(p: float) -> str:
    return "\\num{<0.001}" if p < 0.001 else f"\\num{{{p:.3f}}}"


n_control, n_pasc = int(table["n_control"].iloc[0]), int(table["n_pasc"].iloc[0])
body = "\n".join(
    f"\t\t{LABELS[row.population]} & {cell(row.control)} & {cell(row.pasc)} & "
    f"\\num{{{row.ratio:.1f}}} & \\num{{{row.delta:.2f}}} & {p_cell(row.p_bh)} \\\\"
    for row in table.itertuples()
)
tex = f"""% Generated by src/carryover_table.py from output/endpoints_per_donor.csv -- do not edit.
\\providecommand{{\\revtextii}}[1]{{#1}}
\\begin{{table}}[htbp]
	\\centering
	\\footnotesize
	\\sisetup{{mode=match, reset-text-series=false, propagate-math-font=true}}
	\\caption{{\\protect\\revtextii{{{CAPTION}}}}}\\label{{{LABEL}}}
	\\revtextii{{\\begin{{tabular}}{{@{{}}lllrrr@{{}}}}
		\\toprule
		& \\multicolumn{{2}}{{c}}{{Carry-over (\\%)}} & & & \\\\
		\\cmidrule(lr){{2-3}}
		Population & Control ($n={n_control}$) & Long COVID ($n={n_pasc}$) & Ratio & Cliff's $\\delta$ & $p_\\text{{BH}}$ \\\\
		\\midrule
{body}
		\\bottomrule
	\\end{{tabular}}}}
\\end{{table}}
"""
TEX_OUT.write_text(tex)
print(f"wrote {TEX_OUT}")
