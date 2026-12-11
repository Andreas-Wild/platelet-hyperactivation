"""Scores of the Scientific Reports round-1 validation tasks (reviewer 2).

Task 1, reviewer 2.1 (`segment`): 80 new IFC events, 20 per preparation method,
outlined and classified from scratch. Scored against the pipeline at three levels:
  * detection: every outlined cell against the pipeline's real masks (noise-floor masks
    are discarded, as in the pipeline), matched one-to-one by IoU. Strict: IoU >= 0.5.
    Loose: the centroid of either lies inside the other, because platelets are a few
    pixels across and a one-pixel border shift alone can drop IoU below 0.5.
  * class: platelet, RBC or other, on the loosely matched cells; percentage and kappa.
  * population: the human masks are grouped with the pipeline's own rule (masks at most
    one pixel apart form one object; two or more cells make an aggregate), then objects
    are matched loosely and their populations compared, as in the 3000-image validation.
Events of the `none` stratum, where the pipeline found no real object, measure misses.

Task 3, reviewer 2.5 (`micrograph`): blinded scoring of the fluorescence micrograph
fields with Table 3 of Laubscher et al. 2021 (spreading 1-4 and clumping 1-4 per
field). Task 2 (R2.2) follows.

Inputs come from the annotation app, `~/code/platelet_validation`:
    data/results/<rater>/<task>/<item>.json       one answer per item
    data/results/<rater>/segment/<item>_mask.png  the outlines, 0 = background, 1..N = cells
    keys/micrograph_key.csv                       item -> participant, cohort, method
and, for task 1, from `validation/r2/` here (written by `r2_packets.py`):
    segment_key.csv, segment_objects.csv, segment_pipeline.npz

The key is joined only here, after both raters have finished: the raters never
see it. ST (the independent student) is the reference rater. AW built the packet
and is not blind to it, so AW's scores serve only for rater agreement.

    uv run src/r2_scores.py segment
    uv run src/r2_scores.py micrograph            # reads the app folder
    uv run src/r2_scores.py micrograph --app DIR  # another app folder, e.g. a test fixture

Outputs, in output/r2/:
    segment_cells.csv            every reference cell and test mask, with its match and class
    segment_detection.csv        per comparison and method: recall, precision, IoU, class kappa
    segment_populations.csv      per comparison and method: population agreement of objects
    segment_summary.txt          the numbers for the text
    segment_table.tex            the detection table for the SI (segmentation only)
    micrograph_fields.csv        every scored field, both raters, with the key
    micrograph_participants.csv  per participant and rater: fields scored, median scores
    micrograph_agreement.txt     ST vs AW: exact agreement and quadratic-weighted kappa

The participant is the unit of analysis, as in the paper. Both raters' grades are reported
(AW decision, 2026-12-11). The cohorts are compared on each rater's participant medians with the two-sided Mann-Whitney U test and
Cliff's delta, as in the Methods. With six participants the test has little power: at
3 vs 3 the smallest possible two-sided p is 0.10.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats
from scipy.optimize import linear_sum_assignment

import utils

APP_DIR = Path.home() / "code/platelet_validation"
OUT_DIR = utils.ROOT / "output" / "r2"

#: The reference rater and the second rater, as named in the app.
REFERENCE, SECOND = "shannon", "andreas"
SCORES = ["spreading", "clumping"]
KEY_DIR = utils.ROOT / "validation" / "r2"
CLASSES = ["platelet", "rbc", "other"]
POPULATIONS = ["platelet", "rbc", "aggregate", "irregular"]
STRICT_IOU = 0.5
LEVELS = [1, 2, 3, 4]


def load_answers(app: Path, task: str) -> pd.DataFrame:
    rows = []
    for rater_dir in sorted((app / "data" / "results").iterdir()):
        for path in sorted((rater_dir / task).glob("*.json")):
            record = json.loads(path.read_text())
            row = {
                "rater": record["annotator"],
                "item": record["item_id"],
                "unusable": bool(record.get("field_unusable", False)),
                "note": record.get("note", ""),
            }
            row.update(record.get("answers", {}))
            rows.append(row)
    return pd.DataFrame(rows)


def weighted_kappa(a: np.ndarray, b: np.ndarray, levels=LEVELS) -> float:
    """Cohen's kappa with quadratic weights, for ordinal scores."""
    index = {level: i for i, level in enumerate(levels)}
    k = len(levels)
    observed = np.zeros((k, k))
    for x, y in zip(a, b):
        observed[index[x], index[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    i, j = np.indices((k, k))
    weights = (i - j) ** 2 / (k - 1) ** 2
    return 1 - (weights * observed).sum() / (weights * expected).sum()


def micrograph(app: Path) -> None:
    key = pd.read_csv(app / "keys" / "micrograph_key.csv")
    answers = load_answers(app, "micrograph")
    done = answers.groupby("rater")["item"].nunique()
    print("fields saved per rater:", done.to_dict(), "of", len(key))
    if done.get(REFERENCE, 0) < len(key):
        raise SystemExit(f"{REFERENCE} has not finished; the key stays closed until then")
    cohorts_known = not (key["cohort"] == "unknown").any()
    if not cohorts_known:
        print("keys/micrograph_key.csv still has unknown cohorts (CV to supply): "
              "agreement and participant grades only, no cohort comparison")

    fields = answers.merge(key, on="item", how="left", validate="many_to_one")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields.to_csv(OUT_DIR / "micrograph_fields.csv", index=False)

    usable = fields[~fields["unusable"]]
    per_participant = (
        usable.groupby(["rater", "cohort", "participant"])
        .agg(
            fields=("item", "nunique"),
            **{f"{s}_median": (s, "median") for s in SCORES},
            **{f"{s}_mean": (s, "mean") for s in SCORES},
        )
        .reset_index()
    )
    unusable = fields[fields["unusable"]].groupby(["rater", "participant"]).size()
    per_participant["unusable"] = [
        int(unusable.get((r, p), 0))
        for r, p in zip(per_participant["rater"], per_participant["participant"])
    ]
    per_participant.to_csv(OUT_DIR / "micrograph_participants.csv", index=False)
    print(per_participant.to_string(index=False))

    both = usable.pivot_table(index="item", columns="rater", values=SCORES)
    lines = []
    for score in SCORES:
        pair = both[score][[REFERENCE, SECOND]].dropna().astype(int)
        exact = (pair[REFERENCE] == pair[SECOND]).mean()
        within_one = ((pair[REFERENCE] - pair[SECOND]).abs() <= 1).mean()
        kappa = weighted_kappa(pair[REFERENCE].to_numpy(), pair[SECOND].to_numpy())
        lines.append(
            f"{score}: n={len(pair)} fields, exact agreement {exact:.1%}, "
            f"within one level {within_one:.1%}, quadratic-weighted kappa {kappa:.2f}"
        )
    for score in SCORES:
        pair = both[score][[REFERENCE, SECOND]].dropna().astype(int)
        lines.append(f"{score} confusion (rows {REFERENCE}, columns {SECOND})")
        lines.append(pd.crosstab(pair[REFERENCE], pair[SECOND]).to_string())
        lines.append(f"{score} distribution: {REFERENCE} {pair[REFERENCE].value_counts().sort_index().to_dict()}, "
                     f"{SECOND} {pair[SECOND].value_counts().sort_index().to_dict()}")
    for rater in (REFERENCE, SECOND):
        sub = fields[fields["rater"] == rater]
        lines.append(f"{rater}: unusable {int(sub['unusable'].sum())}, notes {int(sub['note'].fillna('').astype(bool).sum())}")
    for rater in (REFERENCE, SECOND):
        graded = per_participant[per_participant["rater"] == rater] if cohorts_known else per_participant.iloc[0:0]
        for score in SCORES:
            control = graded.loc[graded["cohort"] == "control", f"{score}_median"].to_numpy()
            pasc = graded.loc[graded["cohort"] != "control", f"{score}_median"].to_numpy()
            if control.size and pasc.size:
                higher = np.sum(pasc[:, None] > control[None, :])
                lower = np.sum(pasc[:, None] < control[None, :])
                delta = (higher - lower) / (control.size * pasc.size)
                # Every median tied: no difference to test, and scipy returns nan.
                tied = np.ptp(np.concatenate([control, pasc])) == 0
                p = 1.0 if tied else stats.mannwhitneyu(control, pasc, alternative="two-sided").pvalue
                lines.append(
                    f"{score}, {rater} participant medians: control n={control.size} "
                    f"median {np.median(control):g} range {control.min():g}-{control.max():g}; "
                    f"Long COVID n={pasc.size} median {np.median(pasc):g} "
                    f"range {pasc.min():g}-{pasc.max():g}; Cliff's delta {delta:+.2f}, "
                    f"Mann-Whitney p {p:.3f}"
                )
    if cohorts_known:
        (OUT_DIR / "micrograph_table.tex").write_text(micrograph_table(usable))
    text = "\n".join(lines)
    (OUT_DIR / "micrograph_agreement.txt").write_text(text + "\n")
    print(text)


def micrograph_table(usable: pd.DataFrame) -> str:
    """The SI participant table: images graded and median (range) grades of both observers."""
    names = {REFERENCE: "1", SECOND: "2"}
    rows = []
    for cohort in ("control", "pasc"):
        sub = usable[usable["cohort"] == cohort]
        for participant in sorted(sub["participant"].unique(), key=lambda x: int(x.split()[-1])):
            part = sub[sub["participant"] == participant]
            cells = [rf"Participant {participant.split()[-1]}", COHORT_HEADS[cohort],
                     rf"\num{{{part['item'].nunique()}}}"]
            for score in SCORES:
                for rater in (REFERENCE, SECOND):
                    g = part.loc[part["rater"] == rater, score]
                    cells.append(rf"\num{{{g.median():g}}} (\num{{{g.min():g}}}--\num{{{g.max():g}}})")
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
    rows.pop()
    caption = (
        r"\textbf{Blinded grading of the \gls{hpo} micrographs per participant.} "
        r"Every stored micrograph of each participant was graded for spreading and clumping on a scale of one to four. "
        r"Both observers were blinded to participant and cohort. "
        r"Entries are the median grade over the images of a participant, with the range in parentheses. "
        r"Observer~1 is the independent annotator. "
        r"No image was ungradable."
    )
    lines = [
        "% Generated by src/r2_scores.py micrograph from the annotation app and its key -- do not edit.",
        r"\providecommand{\revtextii}[1]{#1}",
        r"\begin{table}[htbp]",
        "\t\\centering",
        "\t\\footnotesize",
        "\t\\sisetup{mode=match, reset-text-series=false, propagate-math-font=true}",
        f"\t\\caption{{\\protect\\revtextii{{{caption}}}}}\\label{{tab:micrograding}}",
        "\t\\revtextii{\\begin{tabular}{@{}llrllll@{}}",
        "\t\t\\toprule",
        r"\t\t& & & \multicolumn{2}{c}{Spreading} & \multicolumn{2}{c}{Clumping} \\".replace("\\t", "\t"),
        r"\t\t\cmidrule(lr){4-5} \cmidrule(l){6-7}".replace("\\t", "\t"),
        r"\t\tParticipant & Cohort & Images & Observer 1 & Observer 2 & Observer 1 & Observer 2 \\".replace("\\t", "\t"),
        "\t\t\\midrule",
        *["\t\t" + row for row in rows],
        "\t\t\\bottomrule",
        "\t\\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# --- Task 1: segmentation (R2.1) ---------------------------------------------


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def cohen_kappa(a, b, levels) -> float:
    index = {level: i for i, level in enumerate(levels)}
    table = np.zeros((len(levels), len(levels)))
    for x, y in zip(a, b):
        table[index[x], index[y]] += 1
    n = table.sum()
    if n == 0:
        return float("nan")
    observed = np.trace(table) / n
    expected = (table.sum(axis=1) @ table.sum(axis=0)) / n**2
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def group_masks(label: np.ndarray) -> dict[int, int]:
    """Mask id -> object id with the pipeline's rule (dataset/features/extract.py).

    The foreground is dilated once with a cross, and its 8-connected components are
    the objects: masks at most one pixel apart share an object.
    """
    components, _ = ndimage.label(ndimage.binary_dilation(label > 0), structure=np.ones((3, 3)))
    return {int(m): int(components[label == m].max()) for m in np.unique(label) if m != 0}


def population(classes: list[str]) -> str:
    """An object's population from its cells' classes, as `utils.object_populations`."""
    if len(classes) >= 2:
        return "aggregate"
    return {"platelet": "platelet", "rbc": "rbc"}.get(classes[0], "irregular")


def match(ref: dict[int, np.ndarray], test: dict[int, np.ndarray], rule: str) -> list[tuple[int, int, float]]:
    """One-to-one matches (ref id, test id, IoU), maximising IoU over the allowed pairs."""
    if not ref or not test:
        return []
    ref_ids, test_ids = list(ref), list(test)
    iou = np.zeros((len(ref_ids), len(test_ids)))
    allowed = np.zeros_like(iou, dtype=bool)
    for i, r in enumerate(ref_ids):
        for j, t in enumerate(test_ids):
            inter = np.logical_and(ref[r], test[t]).sum()
            if inter == 0:
                continue
            iou[i, j] = inter / np.logical_or(ref[r], test[t]).sum()
            if rule == "strict":
                allowed[i, j] = iou[i, j] >= STRICT_IOU
            else:
                allowed[i, j] = _centroid_in(ref[r], test[t]) or _centroid_in(test[t], ref[r])
    cost = np.where(allowed, -iou, 1.0)
    rows, cols = linear_sum_assignment(cost)
    return [(ref_ids[i], test_ids[j], float(iou[i, j])) for i, j in zip(rows, cols) if allowed[i, j]]


def _centroid_in(a: np.ndarray, b: np.ndarray) -> bool:
    y, x = np.argwhere(a).mean(axis=0).round().astype(int)
    return bool(b[y, x])


def human_rater(app: Path, rater: str, item: str) -> tuple[np.ndarray, dict[int, str], dict]:
    folder = app / "data" / "results" / rater / "segment"
    record = json.loads((folder / f"{item}.json").read_text())
    mask_path = folder / f"{item}_mask.png"
    shape = tuple(record["image_shape"])
    label = np.asarray(Image.open(mask_path)) if mask_path.exists() else np.zeros(shape, np.uint8)
    classes = {int(k): v for k, v in record.get("classes", {}).items()}
    present = {int(m) for m in np.unique(label) if m != 0}
    if present != set(classes):
        raise ValueError(f"{rater} {item}: mask ids {sorted(present)} vs classes {sorted(classes)}")
    return label.astype(np.int32), classes, record


def pipeline_mask_classes(key: pd.DataFrame) -> dict[tuple[str, int], tuple[str, bool]]:
    """(item, instance) -> (class, real) for every mask of the pipeline in the packet events."""
    donors_csv = pd.read_csv(utils.DONORS_CSV)
    per_method = (set(group["donor"]) for _, group in donors_csv.groupby("method"))
    donors = sorted(set.intersection(*per_method))
    out = {}
    for method, rows in key.groupby("method"):
        gates = utils.marker_gates(method, donors)
        for row in rows.itertuples():
            cols = utils._read(method, row.donor, utils._OBJECT_COLUMNS)
            keep = cols["event_id"] == row.event_id
            cols = {k: v[keep] for k, v in cols.items() if k not in ("neighbours", "neighbour_counts")}
            real, rbc_like, platelet_like = utils._classify_masks(cols, gates["PAC1"], gates["CD62"])
            for inst, r, rb, pl in zip(cols["instance_number"], real, rbc_like, platelet_like):
                out[(row.item, int(inst))] = ("platelet" if pl else "rbc" if rb else "other", bool(r))
    return out


METHOD_HEADS = {"new_method": r"\acrshort{hpo}", "normal_method": "Haematocrit", "prp": r"\acrshort{prp}",
                "whole_blood": r"\acrshort{wb}", "all": "All"}
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def in_words(n: int) -> str:
    """Single-digit numbers in words, as in the paper's style."""
    return WORDS[n] if 0 <= n < 10 else str(n)
RATER_NAMES = {"pipeline": "Pipeline", REFERENCE: "the independent annotator", SECOND: "Annotator~1"}


def segment_table(cells: pd.DataFrame, objects: pd.DataFrame, key: pd.DataFrame) -> str:
    """The SI table: detection of cells and population agreement per method, for the three comparisons."""
    methods = ["new_method", "normal_method", "prp", "whole_blood", "all"]

    def pct(k: int, n: int, ci: bool) -> str:
        if n == 0:
            return "--"
        if not ci:
            return rf"\num{{{100 * k / n:.0f}}}"
        lo, hi = wilson(k, n)
        return rf"\num{{{100 * k / n:.0f}}} [\num{{{100 * lo:.0f}}}, \num{{{100 * hi:.0f}}}]"

    body = []
    for test, ref in [("pipeline", REFERENCE), ("pipeline", SECOND), (SECOND, REFERENCE)]:
        sub = cells[(cells["test"] == test) & (cells["ref"] == ref)]
        title = f"{RATER_NAMES[test]} against {RATER_NAMES[ref]}"
        body.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title[0].upper() + title[1:]}}}}} \\")
        measures = {"Reference cells": [], "Cells found, centroid": [], r"Cells found, IoU $\geq 0.5$": [],
                    "Precision, centroid": [], "Same population, matched objects": []}
        obj = objects[(objects["test"] == test) & (objects["ref"] == ref) & (objects["side"] == "ref")]
        for method in methods:
            part = sub if method == "all" else sub[sub["method"] == method]
            refs, tests = part[part["side"] == "ref"], part[part["side"] == "test"]
            ci = method == "all"
            measures["Reference cells"].append(rf"\num{{{len(refs)}}}")
            measures["Cells found, centroid"].append(pct(int(refs["found_loose"].sum()), len(refs), ci))
            measures[r"Cells found, IoU $\geq 0.5$"].append(pct(int(refs["found_strict"].sum()), len(refs), ci))
            measures["Precision, centroid"].append(pct(int(tests["found_loose"].sum()), len(tests), ci))
            o = obj if method == "all" else obj[obj["method"] == method]
            o = o[o["test_population"].notna()]
            measures["Same population, matched objects"].append(
                pct(int((o["population"] == o["test_population"]).sum()), len(o), ci))
        for name, values in measures.items():
            body.append(rf"\quad {name} & " + " & ".join(values) + r" \\")
        body.append(r"\addlinespace")
    body.pop()

    none_items = set(key.loc[key["stratum"] == "none", "item"])
    st = cells[(cells["test"] == "pipeline") & (cells["ref"] == REFERENCE) & (cells["side"] == "ref")]
    in_none = st[st["item"].isin(none_items)]
    n_events = {m: g["item"].nunique() for m, g in key.groupby("method")}
    caption = (
        r"\textbf{Independent check of the segmentation on new events.} "
        rf"Each preparation method contributed {n_events['new_method']} events, one per participant, "
        r"none of them seen in earlier validation. "
        r"The events were stratified by what the pipeline found. "
        r"Per method, four events each held a platelet, an \gls{rbc}, an aggregate or an irregular object. "
        rf"In four more, the pipeline found no object. In these {len(none_items)} events the independent annotator "
        rf"outlined {in_words(len(in_none))} cells in {in_words(in_none['item'].nunique())} events. "
        r"The annotators outlined every cell from scratch, blinded to participant, method and pipeline output. "
        r"The independent annotator is the reference in the first and third comparisons. "
        r"Annotator~1 designed the classification rules and drew the training labels. "
        r"A reference cell counts as found when it is matched one-to-one to a mask whose centroid lies inside it, "
        r"or which contains its centroid. "
        r"The stricter criterion requires an intersection over union of at least $0.5$. "
        r"Precision is the share of test masks matched to a reference cell. "
        r"Masks below the brightfield noise floor are discarded, as in the pipeline. "
        r"For population agreement, the masks of each rater were grouped into objects with the rule of the pipeline. "
        r"Objects were then matched with the centroid criterion. "
        r"The set is small and stratified towards difficult events. "
        r"Agreement is therefore expected to be lower than in the $3000$ image validation set. "
        r"The largest group of disagreements between the pipeline and the independent annotator were elongated "
        r"\glspl{rbc} assigned to the irregular population. This population is excluded from every endpoint. "
        r"Entries are percentages. The column for all methods gives the 95\% Wilson confidence interval in brackets."
    )
    lines = [
        "% Generated by src/r2_scores.py segment from the annotation app and validation/r2/ -- do not edit.",
        r"\providecommand{\revtextii}[1]{#1}",
        r"\begin{table}[htbp]",
        "\t\\centering",
        "\t\\footnotesize",
        "\t\\sisetup{mode=match, reset-text-series=false, propagate-math-font=true}",
        f"\t\\caption{{\\protect\\revtextii{{{caption}}}}}\\label{{tab:segcheck}}",
        "\t\\revtextii{\\begin{tabular}{@{}lrrrrl@{}}",
        "\t\t\\toprule",
        "\t\t& " + " & ".join(METHOD_HEADS[m] for m in methods) + r" \\",
        "\t\t\\midrule",
        *["\t\t" + line for line in body],
        "\t\t\\bottomrule",
        "\t\\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def segment(app: Path) -> None:
    key = pd.read_csv(KEY_DIR / "segment_key.csv")
    answers = load_answers(app, "segment")
    done = answers.groupby("rater")["item"].nunique()
    print("events saved per rater:", done.to_dict(), "of", len(key))
    for rater in (REFERENCE, SECOND):
        if done.get(rater, 0) < len(key):
            raise SystemExit(f"{rater} has not finished task 1")

    pipeline_labels = np.load(KEY_DIR / "segment_pipeline.npz")
    mask_class = pipeline_mask_classes(key)

    raters = {}
    for rater in (REFERENCE, SECOND):
        raters[rater] = {item: human_rater(app, rater, item) for item in key["item"]}

    def cells_of(source: str, item: str) -> tuple[dict[int, np.ndarray], dict[int, str], np.ndarray]:
        """Cell masks, their classes, and the label image used for grouping."""
        if source == "pipeline":
            label = pipeline_labels[item].astype(np.int32)
            ids = [int(m) for m in np.unique(label) if m != 0]
            real = [m for m in ids if mask_class[(item, m)][1]]
            # Grouping runs on every mask, noise included, as in the pipeline.
            return ({m: label == m for m in real}, {m: mask_class[(item, m)][0] for m in real}, label)
        label, classes, _ = raters[source][item]
        return ({m: label == m for m in classes}, classes, label)

    def objects_of(source: str, item: str) -> list[tuple[np.ndarray, str]]:
        masks, classes, label = cells_of(source, item)
        groups: dict[int, list[int]] = {}
        for m, g in group_masks(label).items():
            if m in masks:
                groups.setdefault(g, []).append(m)
        return [(np.logical_or.reduce([masks[m] for m in ms]), population([classes[m] for m in ms]))
                for ms in groups.values()]

    comparisons = [("pipeline", REFERENCE), (SECOND, REFERENCE), ("pipeline", SECOND)]
    cell_rows, object_rows = [], []
    for test, ref in comparisons:
        for row in key.itertuples():
            ref_masks, ref_classes, _ = cells_of(ref, row.item)
            test_masks, test_classes, _ = cells_of(test, row.item)
            strict = {r for r, _, _ in match(ref_masks, test_masks, "strict")}
            loose = match(ref_masks, test_masks, "loose")
            loose_ref = {r: (t, iou) for r, t, iou in loose}
            loose_test = {t for _, t, _ in loose}
            base = {"test": test, "ref": ref, "item": row.item, "method": row.method,
                    "stratum": row.stratum, "cohort": row.cohort}
            for r, m in ref_masks.items():
                t, iou = loose_ref.get(r, (None, 0.0))
                cell_rows.append({**base, "side": "ref", "id": r, "area_px": int(m.sum()),
                                  "class": ref_classes[r], "found_strict": r in strict,
                                  "found_loose": t is not None, "iou": iou,
                                  "test_class": test_classes[t] if t is not None else None})
            for t, m in test_masks.items():
                cell_rows.append({**base, "side": "test", "id": t, "area_px": int(m.sum()),
                                  "class": test_classes[t], "found_loose": t in loose_test})
            ref_obj, test_obj = objects_of(ref, row.item), objects_of(test, row.item)
            pairs = match(dict(enumerate(o[0] for o in ref_obj)), dict(enumerate(o[0] for o in test_obj)), "loose")
            matched_test = {j for _, j, _ in pairs}
            matched_ref = {i: j for i, j, _ in pairs}
            for i, (_, pop) in enumerate(ref_obj):
                j = matched_ref.get(i)
                object_rows.append({**base, "side": "ref", "population": pop,
                                    "test_population": test_obj[j][1] if j is not None else None})
            for j, (_, pop) in enumerate(test_obj):
                if j not in matched_test:
                    object_rows.append({**base, "side": "test_unmatched", "population": pop,
                                        "test_population": None})

    cells = pd.DataFrame(cell_rows)
    objects = pd.DataFrame(object_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cells.to_csv(OUT_DIR / "segment_cells.csv", index=False)

    detection, population_rows = [], []
    for (test, ref), part in cells.groupby(["test", "ref"], sort=False):
        for method, sub in [("all", part), *part.groupby("method")]:
            refs, tests = sub[sub["side"] == "ref"], sub[sub["side"] == "test"]
            matched = refs[refs["found_loose"]]
            n_ref, n_test = len(refs), len(tests)
            k_loose, k_strict, k_prec = int(refs["found_loose"].sum()), int(refs["found_strict"].sum()), int(tests["found_loose"].sum())
            detection.append({
                "test": test, "ref": ref, "method": method, "events": sub["item"].nunique(),
                "ref_cells": n_ref, "test_cells": n_test,
                "recall_loose": k_loose / n_ref, "recall_loose_ci": wilson(k_loose, n_ref),
                "recall_strict": k_strict / n_ref, "recall_strict_ci": wilson(k_strict, n_ref),
                "precision_loose": k_prec / n_test if n_test else float("nan"),
                "precision_loose_ci": wilson(k_prec, n_test),
                "median_iou": matched["iou"].median(),
                "class_agreement": (matched["class"] == matched["test_class"]).mean(),
                "class_n": len(matched),
                "class_kappa": cohen_kappa(matched["class"], matched["test_class"], CLASSES),
            })
    for (test, ref), part in objects.groupby(["test", "ref"], sort=False):
        for method, sub in [("all", part), *part.groupby("method")]:
            refs = sub[sub["side"] == "ref"]
            matched = refs[refs["test_population"].notna()]
            k = int((matched["population"] == matched["test_population"]).sum())
            population_rows.append({
                "test": test, "ref": ref, "method": method, "ref_objects": len(refs),
                "matched": len(matched), "unmatched_ref": len(refs) - len(matched),
                "unmatched_test": int((sub["side"] == "test_unmatched").sum()),
                "agree": k, "agreement": k / len(matched) if len(matched) else float("nan"),
                "agreement_ci": wilson(k, len(matched)),
                "kappa": cohen_kappa(matched["population"], matched["test_population"], POPULATIONS),
            })
    detection = pd.DataFrame(detection)
    populations = pd.DataFrame(population_rows)
    for table in (detection, populations):
        for column in [c for c in table if c.endswith("_ci")]:
            table[column] = [f"{lo:.3f}-{hi:.3f}" for lo, hi in table[column]]
    detection.to_csv(OUT_DIR / "segment_detection.csv", index=False)
    populations.to_csv(OUT_DIR / "segment_populations.csv", index=False)

    lines = []
    pd.set_option("display.width", 250)
    lines.append(detection.round(3).to_string(index=False))
    lines.append("")
    lines.append(populations.round(3).to_string(index=False))
    for test, ref in comparisons:
        sub = cells[(cells["test"] == test) & (cells["ref"] == ref)]
        refs = sub[sub["side"] == "ref"]
        lines.append(f"\n{test} vs {ref}: confusion of matched cells (rows {ref}, columns {test})")
        matched = refs[refs["found_loose"]]
        lines.append(pd.crosstab(matched["class"], matched["test_class"]).to_string())
        lines.append(f"missed {ref} cells by class: {refs.loc[~refs['found_loose'], 'class'].value_counts().to_dict()}")
        tests = sub[sub["side"] == "test"]
        lines.append(f"extra {test} cells by class: {tests.loc[~tests['found_loose'], 'class'].value_counts().to_dict()}")
        none = refs[refs["stratum"] == "none"]
        lines.append(f"'none' stratum ({int((key['stratum'] == 'none').sum())} events): "
                     f"{len(none)} {ref} cells in {none['item'].nunique()} events, classes {none['class'].value_counts().to_dict()}")
        sub_o = objects[(objects["test"] == test) & (objects["ref"] == ref)]
        m = sub_o[(sub_o["side"] == "ref") & sub_o["test_population"].notna()]
        lines.append(f"population confusion of matched objects (rows {ref}, columns {test})")
        lines.append(pd.crosstab(m["population"], m["test_population"]).to_string())
    for rater in (REFERENCE, SECOND):
        recs = [raters[rater][i][2] for i in key["item"]]
        lines.append(f"\n{rater}: no-object events {sum(r['no_object'] for r in recs)}, "
                     f"unsure {sum(r['unsure'] for r in recs)}, notes {sum(bool(r['note']) for r in recs)}, "
                     f"median seconds per event {np.median([r['seconds_open'] for r in recs]):.0f}")
    (OUT_DIR / "segment_table.tex").write_text(segment_table(cells, objects, key))
    text = "\n".join(lines)
    (OUT_DIR / "segment_summary.txt").write_text(text + "\n")
    print(text)


# --- Task 2: aggregate composition (R2.2) -------------------------------------

COMPOSITIONS = ["platelets_only", "platelets_and_rbcs", "rbcs_only", "single_cell", "debris_other", "cannot_tell"]
CONTACTS = ["contact", "coincidence", "cannot_tell"]
#: The reviewer's three groups, plus the pipeline's over-split single cells.
GROUPS = {"platelets_only": "platelet", "platelets_and_rbcs": "platelet", "rbcs_only": "rbc_only",
          "single_cell": "single_cell", "debris_other": "indeterminate", "cannot_tell": "indeterminate"}
GROUP_ORDER = ["platelet", "rbc_only", "single_cell", "indeterminate"]
COHORT_HEADS = {"control": "Control", "pasc": "Long COVID", "all": "All"}


def load_aggregate(app: Path) -> pd.DataFrame:
    rows = []
    for rater in (REFERENCE, SECOND):
        for path in sorted((app / "data" / "results" / rater / "aggregate").glob("*.json")):
            record = json.loads(path.read_text())
            rows.append({"rater": rater, "item": record["item_id"],
                         **{k: record.get(k) for k in ("composition", "contact", "confidence", "note", "seconds_open")}})
    return pd.DataFrame(rows)


def cluster_permutation_p(flags: pd.Series, cohort: pd.Series, donor: pd.Series,
                          n: int = 20000, seed: int = 0) -> float:
    """Two-sided p for the cohort difference in a proportion, permuting cohort labels over donors.

    Each donor gave two to four aggregates, so events are not independent; the donor is the unit
    that is exchanged, as the participant is the unit of analysis in the paper.
    """
    rng = np.random.default_rng(seed)
    per_donor = pd.DataFrame({"k": flags.astype(int), "donor": donor}).groupby("donor")["k"].agg(["sum", "count"])
    labels = cohort.groupby(donor).first().reindex(per_donor.index).to_numpy() == "pasc"

    def diff(is_pasc: np.ndarray) -> float:
        a, b = per_donor[is_pasc], per_donor[~is_pasc]
        return a["sum"].sum() / a["count"].sum() - b["sum"].sum() / b["count"].sum()

    observed = abs(diff(labels))
    hits = sum(abs(diff(rng.permutation(labels))) >= observed - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def aggregate_table(items: pd.DataFrame, agreement: dict) -> str:
    ref = items[items["rater"] == REFERENCE]
    cohorts = ["control", "pasc", "all"]

    def cell(k: int, n: int, ci: bool) -> str:
        if not ci:
            return rf"\num{{{k}}} (\num{{{100 * k / n:.0f}}})"
        lo, hi = wilson(k, n)
        return rf"\num{{{k}}} (\num{{{100 * k / n:.0f}}}) [\num{{{100 * lo:.0f}}}, \num{{{100 * hi:.0f}}}]"

    def rows_for(column: str, levels: list[str], names: dict[str, str], subset: pd.DataFrame) -> list[str]:
        out = []
        for level in levels:
            values = []
            for cohort in cohorts:
                part = subset if cohort == "all" else subset[subset["cohort"] == cohort]
                values.append(cell(int((part[column] == level).sum()), len(part), cohort == "all"))
            out.append(rf"\quad {names[level]} & " + " & ".join(values) + r" \\")
        return out

    n = {c: len(ref) if c == "all" else int((ref["cohort"] == c).sum()) for c in cohorts}
    multi = ref[ref["composition"] != "single_cell"]
    body = [r"\multicolumn{4}{@{}l}{\textit{Composition}} \\"]
    group_rows = rows_for("group", GROUP_ORDER, {
        "platelet": "Platelet-containing", "rbc_only": r"\Gls{rbc} only",
        "single_cell": "A single cell", "indeterminate": "Indeterminate"}, ref)
    body += group_rows[:1]
    body += rows_for("composition", ["platelets_only", "platelets_and_rbcs"], {
        "platelets_only": r"\quad Platelets only", "platelets_and_rbcs": r"\quad Platelets and \glspl{rbc}"}, ref)
    body += group_rows[1:]
    body.append(r"\addlinespace")
    body.append(r"\multicolumn{4}{@{}l}{\textit{Contact, objects of two or more cells}} \\")
    body += rows_for("contact", CONTACTS, {
        "contact": "Apparent contact", "coincidence": "Possible coincidence", "cannot_tell": "Cannot tell"}, multi)
    caption = (
        r"\textbf{Composition of aggregates in the \gls{hpo} fraction, inspected by eye.} "
        rf"Sixty aggregate objects were drawn at random, {n['control']} per cohort. "
        r"They were dealt evenly over the participants and excluded every event of the validation sets. "
        r"The independent annotator viewed the brightfield image with the PAC-1, CD62P and CD235a channels. "
        r"The object was outlined, and participant, cohort and the classes of the pipeline were hidden. "
        r"A single cell is an object that the pipeline split into two or more masks. "
        r"Indeterminate objects held debris or could not be judged. "
        r"Contact was judged only for objects of two or more cells. "
        rf"Annotator~1 inspected the same objects. The two agreed on composition for "
        rf"{agreement['composition_agree']} of {agreement['n']} objects, $\kappa = {agreement['composition_kappa']:.2f}$. "
        rf"They agreed on contact for {agreement['contact_agree']} of {agreement['contact_n']} objects. "
        r"Entries are counts with percentages in parentheses. "
        r"The column for all participants adds the 95\% Wilson confidence interval in brackets."
    )
    lines = [
        "% Generated by src/r2_scores.py aggregate from the annotation app and validation/r2/ -- do not edit.",
        r"\providecommand{\revtextii}[1]{#1}",
        r"\begin{table}[htbp]",
        "\t\\centering",
        "\t\\footnotesize",
        "\t\\sisetup{mode=match, reset-text-series=false, propagate-math-font=true}",
        f"\t\\caption{{\\protect\\revtextii{{{caption}}}}}\\label{{tab:aggcheck}}",
        "\t\\revtextii{\\begin{tabular}{@{}lrrl@{}}",
        "\t\t\\toprule",
        "\t\t& " + " & ".join(rf"{COHORT_HEADS[c]}, $n = {n[c]}$" for c in cohorts) + r" \\",
        "\t\t\\midrule",
        *["\t\t" + line for line in body],
        "\t\t\\bottomrule",
        "\t\\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def aggregate(app: Path) -> None:
    key = pd.read_csv(KEY_DIR / "aggregate_key.csv")
    answers = load_aggregate(app)
    done = answers.groupby("rater")["item"].nunique()
    print("objects saved per rater:", done.to_dict(), "of", len(key))
    for rater in (REFERENCE, SECOND):
        if done.get(rater, 0) < len(key):
            raise SystemExit(f"{rater} has not finished task 2")
    unknown = set(answers["composition"]) - set(COMPOSITIONS)
    if unknown:
        raise ValueError(f"unknown composition answers {unknown}")

    items = answers.merge(key[["item", "donor", "cohort", "event_id", "n_real", "n_platelet_like",
                               "n_rbc_like", "n_other", "pac1_mean", "cd62_mean", "cd235_mean"]],
                          on="item", how="left", validate="many_to_one")
    items["group"] = items["composition"].map(GROUPS)
    items["platelet"] = items["group"] == "platelet"
    items["pipeline_platelet"] = items["n_platelet_like"] > 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items.to_csv(OUT_DIR / "aggregate_items.csv", index=False)

    ref = items[items["rater"] == REFERENCE].set_index("item")
    sec = items[items["rater"] == SECOND].set_index("item").reindex(ref.index)
    lines = []
    for rater, sub in items.groupby("rater", sort=False):
        lines.append(f"\n{rater}: composition by cohort")
        lines.append(pd.crosstab(sub["composition"], sub["cohort"], margins=True).to_string())
        lines.append(f"{rater}: group by cohort")
        lines.append(pd.crosstab(sub["group"], sub["cohort"], margins=True).to_string())
        lines.append(f"{rater}: contact by cohort (objects of two or more cells)")
        multi = sub[sub["composition"] != "single_cell"]
        lines.append(pd.crosstab(multi["contact"], multi["cohort"], margins=True).to_string())
        lines.append(f"{rater}: unsure {int((sub['confidence'] == 'unsure').sum())}, "
                     f"notes {int(sub['note'].fillna('').astype(bool).sum())}, "
                     f"median seconds per object {sub['seconds_open'].median():.0f}")

    lines.append(f"\n{REFERENCE}: proportions with 95% Wilson intervals")
    for group in GROUP_ORDER:
        for cohort in ("control", "pasc", "all"):
            part = ref if cohort == "all" else ref[ref["cohort"] == cohort]
            k = int((part["group"] == group).sum())
            lo, hi = wilson(k, len(part))
            lines.append(f"  {group:14s} {cohort:8s} {k:2d}/{len(part)} = {k / len(part):.1%} [{lo:.1%}, {hi:.1%}]")
    table = pd.crosstab(ref["cohort"], ref["platelet"]).reindex(columns=[True, False], fill_value=0)
    fisher = stats.fisher_exact(table.to_numpy())
    perm = cluster_permutation_p(ref["platelet"], ref["cohort"], ref["donor"])
    lines.append(f"platelet-containing by cohort: {table[True].to_dict()} of {table.sum(axis=1).to_dict()}; "
                 f"Fisher exact p {fisher.pvalue:.3f}, odds ratio {fisher.statistic:.2f}; "
                 f"donor-level permutation p {perm:.3f}")
    donors_with = ref[ref["platelet"]].groupby("cohort")["donor"].nunique().to_dict()
    lines.append(f"donors with a platelet-containing aggregate: {donors_with} "
                 f"of {ref.groupby('cohort')['donor'].nunique().to_dict()}")
    single = pd.crosstab(ref["cohort"], ref["composition"] == "single_cell")
    lines.append(f"single cell by cohort: Fisher exact p {stats.fisher_exact(single.to_numpy()).pvalue:.3f}, "
                 f"donor-level permutation p "
                 f"{cluster_permutation_p(ref['composition'] == 'single_cell', ref['cohort'], ref['donor']):.3f}")

    lines.append(f"\npipeline mask shapes vs {REFERENCE} (rows: a platelet-like mask in the object)")
    lines.append(pd.crosstab(ref["pipeline_platelet"], ref["group"], margins=True).to_string())
    lines.append(f"pipeline real masks per object vs {REFERENCE} group")
    lines.append(pd.crosstab(ref["n_real"], ref["group"]).to_string())
    lines.append("median marker intensities by group (PAC-1, CD62P, CD235a)")
    lines.append(ref.groupby("group")[["pac1_mean", "cd62_mean", "cd235_mean"]].median().round(1).to_string())

    comp_agree = int((ref["composition"] == sec["composition"]).sum())
    comp_kappa = cohen_kappa(ref["composition"], sec["composition"], COMPOSITIONS)
    group_agree = int((ref["group"] == sec["group"]).sum())
    group_kappa = cohen_kappa(ref["group"], sec["group"], GROUP_ORDER)
    both_multi = ref["contact"].notna() & sec["contact"].notna()
    contact_agree = int((ref.loc[both_multi, "contact"] == sec.loc[both_multi, "contact"]).sum())
    contact_kappa = cohen_kappa(ref.loc[both_multi, "contact"], sec.loc[both_multi, "contact"], CONTACTS)
    lines.append(f"\n{REFERENCE} vs {SECOND}: composition {comp_agree}/{len(ref)}, kappa {comp_kappa:.2f}; "
                 f"group {group_agree}/{len(ref)}, kappa {group_kappa:.2f}; "
                 f"contact {contact_agree}/{int(both_multi.sum())}, kappa {contact_kappa:.2f}")
    lines.append(pd.crosstab(ref["composition"], sec["composition"], rownames=[REFERENCE], colnames=[SECOND]).to_string())
    lines.append(pd.crosstab(ref["contact"].fillna("n/a"), sec["contact"].fillna("n/a"),
                             rownames=[REFERENCE], colnames=[SECOND]).to_string())
    differ = ref.index[ref["composition"] != sec["composition"]]
    lines.append("composition disagreements: " + ", ".join(
        f"{i} {ref.at[i, 'cohort']} {ref.at[i, 'composition']}/{sec.at[i, 'composition']}" for i in differ))

    agreement = {"n": len(ref), "composition_agree": comp_agree, "composition_kappa": comp_kappa,
                 "contact_agree": contact_agree, "contact_n": int(both_multi.sum())}
    (OUT_DIR / "aggregate_table.tex").write_text(aggregate_table(items, agreement))
    text = "\n".join(lines)
    (OUT_DIR / "aggregate_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["segment", "aggregate", "micrograph"])
    parser.add_argument("--app", type=Path, default=APP_DIR)
    args = parser.parse_args()
    {"segment": segment, "aggregate": aggregate, "micrograph": micrograph}[args.task](args.app)
