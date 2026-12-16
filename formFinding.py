#!/usr/bin/env python3
"""
formFinding.py - creates lamp from sound files

Bird-song recordings -> peaks -> inflated lamp form -> unrolled strips with glue tabs -> SVG cut sheets.
PeakDetection (peakDetection.py) -> LampInflater (lampInflater.py) -> StripSplitter (stripSplitter.py)

    python formFinding.py                            # asks you to type the folder
    python formFinding.py birdSoundData/Blue_Jay     # every .mp3 and .wav in the folder, one lamp slice each

Change the lamp by editing SETTINGS below.
Output in OUT_FOLDER: sheet_NN.svg (red = cut, blue dashed = score), all_sheets.svg, lamp.obj (if WRITE_OBJ).
"""
import os
import sys
from pathlib import Path

from lampInflater import LampInflater
from peakDetection import PeakDetection
from stripSplitter import StripSplitter

folder = "/Users/yutong.zhao/Documents/GitHub/The-Lamp/birdSoundData/Blue_Jay"

OUT_FOLDER = "cutfiles"
UNITS = "in"        # SVG unit per model unit
WRITE_OBJ = False   # also write lamp.obj

# Slider values from the .gh file (except pieces)
SETTINGS = dict(
    song=-1,            # -1 = every song, or the number of a single song (0 = first)
    max_gap=1.0, fit_each=False, r_len=2.0, theta_weight=0.9,
    freq_range="song",  # pitch range: "song" (per song), "all" (across songs) or "fixed" (2500-8000 Hz)
    radius=6.0, height=60.0, margin=2.0, u_mult=5, v_count=23,
    load=1.5, spring_strength=0.1266, spring_mult=1.0, song_strength=10000.0, planar_strength=200.0,
    pieces=2,           # pieces each horizontal ring is split into
    slit_thickness=0.449, slit_width=0.716,
    tab_sides="all",    # glue tabs on "all" seam edges or "one" side
    sheet_w=24.0, sheet_h=18.0, sheet_gap=0.191, rotations=70,
    max_iter=50000, threshold=1e-6,
)


def choose_folder(path):
    """Return the folder given on the command line, or ask for one."""
    # text = sys.argv[1] if len(sys.argv) > 1 else input("Enter the folder with the .mp3 files: ")
    
    # Strip quotes/spaces left over from drag-and-drop or copy-paste
    folder = Path(path.strip().strip("'\"")).expanduser()
    if not folder.is_dir():
        sys.exit(f"'{folder}' is not a folder.")
    return folder


def load_songs(folder):
    """Return [(name, [(time_s, frequency_hz, intensity_db), ...]), ...], one per .mp3 or .wav."""
    songs = []
    for file in sorted(f for f in folder.iterdir() if f.suffix.lower() in (".mp3", ".wav")):
        peaks = PeakDetection(file).get_peaks()
        songs.append((file.stem, peaks))
    return songs


def main():
    songs = load_songs(choose_folder(folder))
    print(f"Read {len(songs)} song file(s):")

    lamp = LampInflater(songs, SETTINGS).inflate()
    strips = StripSplitter(lamp, SETTINGS).split().nest()

    strips.write(OUT_FOLDER, UNITS)
    if WRITE_OBJ:
        lamp.write_obj(os.path.join(OUT_FOLDER, "lamp.obj"))

    print(f"{lamp.V} rings -> {len(strips.pieces)} pieces on {len(strips.sheets)} sheet(s) in {OUT_FOLDER}/")
    if strips.oversize:
        print(f"WARNING: {len(strips.oversize)} piece(s) bigger than one sheet were left out: "
              f"{', '.join(strips.oversize)}. Raise pieces or enlarge sheet_w/sheet_h in SETTINGS.")


if __name__ == "__main__":
    main()
