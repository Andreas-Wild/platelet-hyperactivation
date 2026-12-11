"""Blinded image packets for the independent validation asked for by reviewer 2 (round 1).

Two packets are drawn for the annotation app in `~/code/platelet_validation`:

  * `segment` (reviewer 2.1): 20 events per preparation method, 80 in all, for an independent
    annotator to outline and classify every cell from scratch. Each of the 20 donors gives one event
    per method. The events are stratified by what the pipeline found in them, so that every
    population and the events the pipeline judged empty are represented: per method, four events
    holding a platelet, an RBC, an aggregate and an irregular object, and four events in which the
    pipeline found no object after the noise filter. Those last four test for missed objects. The
    strata rotate over donors and methods, and donors are dealt in a cohort-interleaved order.
  * `aggregate` (reviewer 2.2): 60 HPO aggregate objects, 30 per cohort, dealt over the donors of
    each cohort one per pass, for the annotator to judge from brightfield and fluorescence.

Both exclude every event of the 3000-image set and the 50-image panel, and the aggregate packet also
excludes the events of the segment packet. The segmentation training images come from other
acquisitions, so they cannot recur here.

Blinding: a packet holds only the images, a fixed display window per channel, and an item number
in shuffled order. The preparation method, donor, cohort and every pipeline output stay in the
answer keys written here, which the annotator never sees. The aggregate packet adds the outline of
the object's mask union, which locates the object without showing how many masks it has.

Display windows are computed per packet and method over the sampled events, as in
`representative_cells.py`: brightfield linear, fluorescence arcsinh, so dim cells stay visible.

    uv run src/r2_packets.py [--out <packets folder>]

This script reads the raw HDF5 acquisitions beside the repository, like `validation_sample.py`.
Writes:

    <out>/segment/   manifest.json, items/S01.npz ...     to copy into the app's data folder
    <out>/aggregate/ manifest.json, items/A01.npz ...
    validation/r2/segment_key.csv        item -> method, donor, cohort, event, stratum
    validation/r2/segment_objects.csv    the pipeline's objects in every item, with populations
    validation/r2/segment_pipeline.npz   the pipeline's label image of every item, for scoring
    validation/r2/aggregate_key.csv      item -> donor, cohort, event, members and their mask shapes
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import utils
from validation_sample import MASK_RUN, cohort_interleaved, find_h5

SEED = 20261209

STRATA = ("platelet", "rbc", "aggregate", "irregular", "none")
PER_METHOD = 20
AGGREGATES_PER_COHORT = 30

#: Channel order inside `events/<event_id>`, from experiment.json (kept channels 1, 2, 3, 6, 7).
CHANNELS = {"bf": 0, "pac1": 1, "cd62p": 2, "ssc": 3, "cd235a": 4}
FLUORESCENCE = ("pac1", "cd62p", "cd235a", "ssc")

DEFAULT_OUT = Path.home() / "code/platelet_validation/data/packets"
KEY_DIR = utils.ROOT / "validation" / "r2"
EARLIER_SETS = (
    utils.ROOT / "validation" / "labelled_3000" / "answer_key.csv",
    utils.ROOT / "validation" / "panel_50" / "answer_key.csv",
)

_COLUMNS = (*utils._OBJECT_COLUMNS, "bbox_x", "bbox_y", "bbox_w", "bbox_h")

#: Raw folders named differently from the donor. LV980's PRP was acquired twice, and
#: `data/prp/LV980.parquet` is the feature table of the second acquisition (500551 masks in both).
RAW_FOLDER = {("prp", "LV980"): "LV980_2"}


def raw_h5(method: str, donor: str) -> Path:
    return find_h5(RAW_FOLDER.get((method, donor), donor), method)


# --- What the pipeline found -------------------------------------------------


def pipeline_objects(method: str, donor: str, gates: dict[str, float]) -> pd.DataFrame:
    """One row per object the pipeline formed, with its population and member masks.

    Objects made only of masks below the noise floor are kept but marked `noise`: the pipeline
    discards them, so an event holding nothing else counts as one where it found no object.
    """
    cols = utils._read(method, donor, _COLUMNS)
    real, rbc_like, platelet_like = utils._classify_masks(cols, gates["PAC1"], gates["CD62"])
    labels, codes = utils.object_populations(cols, gates)
    n_objects = codes.size

    def total(weights: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(labels, weights=weights, minlength=n_objects)

    event_id = np.zeros(n_objects, dtype=np.int64)
    event_id[labels] = cols["event_id"]
    order = np.argsort(labels, kind="stable")
    members = (
        pd.Series(cols["instance_number"][order]).groupby(labels[order])
        .apply(lambda group: " ".join(str(int(v)) for v in sorted(group)))
    )
    n_real = total(real).astype(int)
    population = np.asarray(utils._POPULATION_LEVELS, dtype=object)[codes]
    population[n_real == 0] = "noise"
    masks_per_object = total()
    return pd.DataFrame({
        "event_id": event_id,
        "population": population,
        "instances": members.to_numpy(),
        "n_masks": masks_per_object.astype(int),
        "n_real": n_real,
        "n_platelet_like": total(platelet_like).astype(int),
        "n_rbc_like": total(rbc_like).astype(int),
        "n_other": (n_real - total(platelet_like) - total(rbc_like)).astype(int),
        "pac1_mean": total(cols[utils.MARKERS["PAC1"]]) / masks_per_object,
        "cd62_mean": total(cols[utils.MARKERS["CD62"]]) / masks_per_object,
        "cd235_mean": total(cols["ch7_median_intensity"]) / masks_per_object,
    })


def earlier_events() -> set[tuple[str, int]]:
    """(donor, event) of every HPO event already shown to a human annotator."""
    seen = set()
    for path in EARLIER_SETS:
        key = pd.read_csv(path)
        seen |= set(zip(key["donor"], key["event_id"].astype(int)))
    return seen


def n_events(method: str, donor: str) -> int:
    with h5py.File(raw_h5(method, donor), "r") as handle:
        return int(handle.attrs["n_events"])


# --- Drawing the events -------------------------------------------------------


def stratum_pools(
    objects: pd.DataFrame, total_events: int, excluded: set[int], rng: np.random.Generator
) -> dict[str, list[int]]:
    """Shuffled event ids per stratum. An event belongs to every stratum whose population it holds."""
    real = objects[objects["population"] != "noise"]
    pools = {}
    for stratum in STRATA[:-1]:
        events = np.unique(real.loc[real["population"] == stratum, "event_id"])
        pools[stratum] = [int(e) for e in rng.permutation(events) if int(e) not in excluded]
    # Events without a real object: drawn from the whole acquisition, not only from events with masks.
    occupied = set(real["event_id"].astype(int)) | excluded
    empty = []
    while len(empty) < 50:
        event = int(rng.integers(total_events))
        if event not in occupied and event not in empty:
            empty.append(event)
    pools["none"] = empty
    return pools


def draw_segment(
    donors: list[str], cohorts: pd.Series, gates: dict, excluded: set, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict]:
    """One event per donor and method, with the strata rotated so that each gets four donors."""
    rows, objects_by_key = [], {}
    for m, method in enumerate(utils.METHODS):
        order = cohort_interleaved(cohorts.reindex(donors), rng)
        wanted = {donor: STRATA[(i + m) % len(STRATA)] for i, donor in enumerate(order)}
        pools = {}
        for donor in order:
            objects = pipeline_objects(method, donor, gates[method])
            objects_by_key[(method, donor)] = objects
            skip = {e for d, e in excluded if d == donor} if method == "new_method" else set()
            pools[donor] = stratum_pools(objects, n_events(method, donor), skip, rng)

        # A donor whose pool for its stratum is empty swaps strata with one that can take it.
        for donor in order:
            if pools[donor][wanted[donor]]:
                continue
            for other in order:
                a, b = wanted[donor], wanted[other]
                if other != donor and pools[other][a] and pools[donor][b]:
                    wanted[donor], wanted[other] = b, a
                    break
            else:
                raise ValueError(f"no {wanted[donor]} event for {donor} under {method}")

        for donor in order:
            stratum = wanted[donor]
            rows.append({"method": method, "donor": donor, "cohort": cohorts[donor],
                         "event_id": pools[donor][stratum][0], "stratum": stratum})
    return pd.DataFrame(rows), objects_by_key


def draw_aggregates(
    donors: list[str], cohorts: pd.Series, gates: dict, excluded: set, rng: np.random.Generator
) -> pd.DataFrame:
    """`AGGREGATES_PER_COHORT` HPO aggregates per cohort, one per donor per pass."""
    rows = []
    for cohort in ("control", "pasc"):
        members = [d for d in donors if cohorts[d] == cohort]
        pools = {}
        for donor in members:
            objects = pipeline_objects("new_method", donor, gates["new_method"])
            aggregates = objects[objects["population"] == "aggregate"]
            keep = [i for i in aggregates.index
                    if (donor, int(aggregates.at[i, "event_id"])) not in excluded]
            pools[donor] = [aggregates.loc[i] for i in rng.permutation(keep)]
        order = list(rng.permutation(members))
        picked: list[dict] = []
        used_events: set[tuple[str, int]] = set()
        while len(picked) < AGGREGATES_PER_COHORT:
            progress = False
            for donor in order:
                while pools[donor]:
                    row = pools[donor].pop()
                    key = (donor, int(row["event_id"]))
                    if key in used_events:
                        continue
                    used_events.add(key)
                    picked.append({"donor": donor, "cohort": cohort, **row.to_dict()})
                    progress = True
                    break
                if len(picked) == AGGREGATES_PER_COHORT:
                    break
            if not progress:
                raise ValueError(f"too few aggregates in the {cohort} cohort")
        rows.extend(picked)
    return pd.DataFrame(rows)


# --- Cutting and writing -------------------------------------------------------


def read_event(method: str, donor: str, event_id: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    with h5py.File(raw_h5(method, donor), "r") as handle:
        stack = np.asarray(handle["events"][str(event_id)])
        label = np.asarray(handle[f"masks/{MASK_RUN}"][str(event_id)])
    return {name: stack[index].astype(np.uint16) for name, index in CHANNELS.items()}, label


def display_windows(stacks: list[dict[str, np.ndarray]]) -> dict[str, list[float]]:
    """Brightfield `[low, high]`; fluorescence `[low, high, cofactor]` on an arcsinh scale.

    Fluorescence starts at the background median, so an unstained cell shows on black and only
    signal above background lights up. The cofactor is one noise width above the median, so faint
    signal is lifted, and the top is the brightest 0.05% of pixels, or ten noise widths if higher.
    """
    windows = {}
    for name in CHANNELS:
        pixels = np.concatenate([s[name].ravel() for s in stacks]).astype(np.float64)
        if name == "bf":
            low, high = np.percentile(pixels, [1, 99.8])
            windows[name] = [float(low), float(high)]
        else:
            background, one_sigma, top = np.percentile(pixels, [50, 84.1, 99.95])
            noise = max(one_sigma - background, 1.0)
            windows[name] = [float(background), float(max(top, background + 10 * noise)), float(noise)]
    return windows


def write_packet(out: Path, task: str, prefix: str, items: list[dict], extra: dict) -> list[str]:
    """Shuffle, number and write the items. Returns the item ids in the order of `items`."""
    folder = out / task
    (folder / "items").mkdir(parents=True, exist_ok=True)
    for stale in (folder / "items").glob("*.npz"):
        stale.unlink()
    width = len(str(len(items)))
    ids = [f"{prefix}{n + 1:0{width}d}" for n in range(len(items))]
    manifest_items = []
    for item_id, item in sorted(zip(ids, items), key=lambda pair: pair[0]):
        np.savez_compressed(folder / "items" / f"{item_id}.npz", **item["arrays"])
        manifest_items.append({"id": item_id, "file": f"items/{item_id}.npz",
                               "windows": item["windows"], "shape": list(item["arrays"]["bf"].shape)})
    manifest = {"task": task, "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seed": SEED, "items": manifest_items, **extra}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)

    donors_csv = pd.read_csv(utils.DONORS_CSV)
    cohorts = donors_csv.drop_duplicates("donor").set_index("donor")["cohort"]
    per_method = (set(group["donor"]) for _, group in donors_csv.groupby("method"))
    donors = sorted(set.intersection(*per_method))
    gates = {method: utils.marker_gates(method, donors) for method in utils.METHODS}
    excluded = earlier_events()
    KEY_DIR.mkdir(parents=True, exist_ok=True)

    # --- Task 1: segment
    sample, objects_by_key = draw_segment(donors, cohorts, gates, excluded, rng)
    events = [read_event(r.method, r.donor, int(r.event_id)) for r in sample.itertuples()]
    windows = {method: display_windows([events[i][0] for i in np.flatnonzero(sample["method"] == method)])
               for method in utils.METHODS}
    shuffle = rng.permutation(len(sample))
    sample = sample.iloc[shuffle].reset_index(drop=True)
    events = [events[i] for i in shuffle]
    items = [{"arrays": stack, "windows": windows[method]}
             for (stack, _), method in zip(events, sample["method"])]
    sample.insert(0, "item", write_packet(args.out, "segment", "S", items, {}))
    sample.to_csv(KEY_DIR / "segment_key.csv", index=False)
    np.savez_compressed(KEY_DIR / "segment_pipeline.npz",
                        **{item: label for item, (_, label) in zip(sample["item"], events)})
    object_rows = []
    for row in sample.itertuples():
        objects = objects_by_key[(row.method, row.donor)]
        for _, obj in objects[objects["event_id"] == row.event_id].iterrows():
            object_rows.append({"item": row.item, **obj.to_dict()})
    pd.DataFrame(object_rows).to_csv(KEY_DIR / "segment_objects.csv", index=False)

    # --- Task 2: aggregate
    shown = excluded | {(d, int(e)) for d, e, m in zip(sample["donor"], sample["event_id"], sample["method"])
                        if m == "new_method"}
    aggregates = draw_aggregates(donors, cohorts, gates, shown, rng)
    cut = []
    for row in aggregates.itertuples():
        stack, label = read_event("new_method", row.donor, int(row.event_id))
        members = [int(v) for v in str(row.instances).split()]
        cut.append({**stack, "outline": np.isin(label, members)})
    agg_windows = display_windows(cut)
    shuffle = rng.permutation(len(aggregates))
    aggregates = aggregates.iloc[shuffle].reset_index(drop=True)
    items = [{"arrays": cut[i], "windows": agg_windows} for i in shuffle]
    aggregates.insert(0, "item", write_packet(args.out, "aggregate", "A", items, {}))
    aggregates.to_csv(KEY_DIR / "aggregate_key.csv", index=False)

    print(f"segment: {len(sample)} events, strata\n{pd.crosstab(sample['method'], sample['stratum'])}")
    print(f"cohorts per method\n{pd.crosstab(sample['method'], sample['cohort'])}")
    print(f"aggregate: {len(aggregates)} objects\n{aggregates.groupby('cohort')['donor'].value_counts().unstack(0)}")
    print(f"packets in {args.out}, keys in {KEY_DIR}")


if __name__ == "__main__":
    main()
