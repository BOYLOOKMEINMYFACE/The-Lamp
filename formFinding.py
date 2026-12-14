#!/usr/bin/env python3
"""
formFinding.py - Python port of callingFormFind.gh.

Bird-song peak CSVs -> inflated lamp form -> unrolled strips with glue tabs -> SVG cut sheets.

    python formFinding.py                                   # pick a CSV folder interactively
    python formFinding.py path/to/folder -o cutfiles        # every peaks_*.csv in the folder
    python formFinding.py a.csv b.csv --song 0 --pieces 2 --sheet 24 18

CSV columns: time_s, frequency_hz, intensity_db. Needs numpy.
Classes live in lampInflater.py and stripSplitter.py.

Output: sheet_NN.svg (red = cut, blue dashed = score), all_sheets.svg, lamp.obj (--obj).
"""
import argparse, csv, glob, os, sys

from lampInflater import LampInflater
from stripSplitter import StripSplitter

# Slider values from the .gh file (except pieces)
DEFAULTS = dict(
    song=-1, max_gap=1.0, fit_each=False, y_len=15.0, z_len=5.0, r_min=1.5, r_max=5.0, spacing=30.0,
    radius=6.0, height=60.0, margin=2.0, u_mult=5, v_count=23, place_col=0,
    load=5.1, spring_strength=0.1266, spring_mult=1.0, rim_strength=1e6, song_strength=10000.0,
    pieces=3, slit_thickness=0.449, slit_width=0.716, tab_sides="all",
    sheet_w=24.0, sheet_h=18.0, sheet_gap=0.191, rotations=70,
    max_iter=50000, threshold=1e-6,
)

# ---------------------------------------------------------------- input
def read_csv(path):
    """Return (name, sorted rows of (time, freq, dB))."""
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append((float(r["time_s"]), float(r["frequency_hz"]), float(r["intensity_db"])))
            except (KeyError, ValueError, TypeError):
                continue
    if not rows:
        raise ValueError(f"{path}: no rows with time_s, frequency_hz, intensity_db")
    name = os.path.basename(path)
    name = name[6:-4] if name.startswith("peaks_") else os.path.splitext(name)[0]
    return name, sorted(rows)


def collect_files(inputs):
    """Expand folders to their peaks_*.csv (or *.csv) files."""
    files = []
    for item in inputs:
        if os.path.isdir(item):
            files += sorted(glob.glob(os.path.join(item, "peaks_*.csv"))) or sorted(glob.glob(os.path.join(item, "*.csv")))
        else:
            files.append(item)
    if not files:
        sys.exit("No CSV files found.")
    return sorted(files)


def choose_folder():
    """Ask the user to pick a CSV folder under the script's directory, or type a path."""
    here = os.path.dirname(os.path.abspath(__file__))
    options = sorted({os.path.dirname(f) for f in glob.glob(os.path.join(here, "**", "*.csv"), recursive=True)})
    if options:
        print("Folders with CSV files:")
        for i, d in enumerate(options, 1):
            print(f"  [{i}] {os.path.relpath(d, here)}  ({len(glob.glob(os.path.join(d, '*.csv')))} csv)")
    while True:
        ans = input("Pick a number or type a folder path: ").strip().strip("'\"")
        if not ans:
            continue
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            return options[int(ans) - 1]
        path = os.path.expanduser(ans)
        if not os.path.isabs(path) and not os.path.isdir(path):
            path = os.path.join(here, path)
        if os.path.isdir(path):
            return path
        print(f"  Not a folder: {ans}")


# ---------------------------------------------------------------- CLI
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="CSV files and/or folders (omit to choose a folder)")
    ap.add_argument("-o", "--out", default="cutfiles", help="output folder (default: cutfiles)")
    ap.add_argument("--obj", action="store_true", help="also write lamp.obj")
    ap.add_argument("--units", default="in", help="SVG unit per model unit (default: in)")
    ap.add_argument("--sheet", nargs=2, type=float, metavar=("W", "H"), help="sheet size (default 24 18)")
    ap.add_argument("--tab-sides", choices=["all", "one"], help="tabs on every seam edge or one side")
    for k, v in DEFAULTS.items():
        if k in ("tab_sides", "sheet_w", "sheet_h"):
            continue
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, action="store_true", default=None)
        else:
            ap.add_argument(flag, type=type(v), default=None, help=f"default {v}")
    a = ap.parse_args()

    p = dict(DEFAULTS)
    for k in DEFAULTS:
        val = getattr(a, k, None)
        if val is not None:
            p[k] = val
    if a.sheet:
        p["sheet_w"], p["sheet_h"] = a.sheet
    if a.tab_sides:
        p["tab_sides"] = a.tab_sides
    return a, p


def main():
    a, p = parse_args()
    songs = [read_csv(fp) for fp in collect_files(a.inputs or [choose_folder()])]
    print(f"Read {len(songs)} song file(s):")

    lamp = LampInflater(songs, p).inflate()
    strips = StripSplitter(lamp, p).split().nest()

    strips.write(a.out, a.units)
    if a.obj:
        lamp.write_obj(os.path.join(a.out, "lamp.obj"))

    print(f"{lamp.U} strips -> {len(strips.pieces)} pieces on {len(strips.sheets)} sheet(s) in {a.out}/")
    if strips.oversize:
        print(f"WARNING: {len(strips.oversize)} piece(s) bigger than one sheet were left out: "
              f"{', '.join(strips.oversize)}. Raise --pieces or enlarge --sheet.")


if __name__ == "__main__":
    main()
