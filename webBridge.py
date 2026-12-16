"""
webBridge.py - lets index.html run formFinding.py inside the browser (Pyodide).

lampWorker.js loads this next to the unmodified formFinding.py, lampInflater.py, peakDetection.py and
stripSplitter.py. Every lamp on the page comes from formFinding.main(), so edits to those files
(including SETTINGS) show up on the website. Not used when you run formFinding.py yourself.
"""
import base64
import io
import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import numpy as np

AUDIO = {}    # stem of a recording -> mono samples, decoded by the browser
SOURCES = {}  # source id -> (songs, number of recordings skipped for having no peaks)
OUT = Path("/lamp/cutfiles")


# ---------------------------------------------------------------- librosa stand-in
# librosa cannot be installed in Pyodide. These are the five functions peakDetection.py calls,
# with librosa's defaults; the browser has already decoded the sound.
def _load(path, sr=44100, mono=True):
    return AUDIO[Path(path).stem], sr


def _stft(y, n_fft=2048, hop_length=512):
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    y = np.pad(y, n_fft // 2)
    starts = np.arange(0, len(y) - n_fft + 1, hop_length)
    out = np.empty((n_fft // 2 + 1, len(starts)), np.float32)  # magnitudes: peakDetection only uses np.abs
    for i in range(0, len(starts), 512):  # in blocks, because browser memory is limited
        frames = y[starts[i:i + 512, None] + np.arange(n_fft)]
        out[:, i:i + 512] = np.abs(np.fft.rfft(frames * window, axis=1)).T
    return out


def _amplitude_to_db(S, ref=np.max, amin=1e-5, top_db=80.0):
    db = 20 * np.log10(np.maximum(amin, S)) - 20 * np.log10(max(amin, ref(S)))
    return np.maximum(db, db.max() - top_db)


_librosa = types.ModuleType("librosa")
_librosa.load = _load
_librosa.stft = _stft
_librosa.amplitude_to_db = _amplitude_to_db
_librosa.fft_frequencies = lambda sr, n_fft: np.fft.rfftfreq(n_fft, 1 / sr)
_librosa.frames_to_time = lambda frames, sr, hop_length: frames * hop_length / sr
sys.modules["librosa"] = _librosa


import formFinding  # noqa: E402  (must follow the stand-in above)

DEFAULTS = dict(formFinding.SETTINGS)
_load_songs = formFinding.load_songs
_made = {}


class _Lamp(formFinding.LampInflater):
    def inflate(self):
        _made["lamp"] = self
        return super().inflate()


class _Strips(formFinding.StripSplitter):
    def __init__(self, *args):
        super().__init__(*args)
        _made["strips"] = self


formFinding.LampInflater, formFinding.StripSplitter = _Lamp, _Strips


# ---------------------------------------------------------------- called by lampWorker.js
def defaults():
    return json.dumps(DEFAULTS)


def add_audio(name, samples):
    AUDIO[Path(name).stem] = np.asarray(samples.to_py(), dtype=np.float32)


def add_source(source):
    """Find the peaks in the sounds given to add_audio() and keep them as one set of songs."""
    folder = Path("/lamp/recordings")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for stem in AUDIO:
        (folder / f"{stem}.mp3").touch()  # load_songs() looks for .mp3 names; samples are in AUDIO
    try:
        songs = _load_songs(folder)
    finally:
        AUDIO.clear()
    kept = [s for s in songs if s[1]]
    if not kept:
        raise ValueError("No peaks were found in these recordings.")
    SOURCES[source] = kept, len(songs) - len(kept)


def build(source, settings):
    """Run formFinding.main() on a source and return everything the page draws, as JSON."""
    songs, skipped = SOURCES[source]
    p = {**DEFAULTS, **json.loads(settings)}
    if p["r_len"] >= p["radius"]:
        raise ValueError("Fold depth must be smaller than the base radius.")
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    formFinding.SETTINGS = p
    formFinding.folder = str(OUT.parent)
    formFinding.load_songs = lambda folder: songs
    formFinding.OUT_FOLDER, formFinding.WRITE_OBJ = str(OUT), True
    formFinding.main()

    lamp, strips = _made["lamp"], _made["strips"]
    middle = lamp.ORIGIN + [0, 0, p["height"] / 2]  # the page turns the lamp about its centre
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(OUT.iterdir()):
            z.write(file, file.name)
    return json.dumps(dict(
        vertices=(lamp.X - middle).round(5).tolist(),
        faces=lamp.faces.tolist(),
        targets=[(t - middle).round(5).tolist() for t in lamp.targets],
        strips=lamp.V, pieces=len(strips.pieces), oversize=strips.oversize, skipped=skipped,
        songs=[dict(name=n.split(" - ")[0], peaks=[[q[0], q[2]] for q in rows]) for n, rows in songs],
        sheets=[f.read_text() for f in sorted(OUT.glob("sheet_*.svg"), key=lambda f: int(f.stem[6:]))],
        exports=dict(obj=(OUT / "lamp.obj").read_text(), svg=(OUT / "all_sheets.svg").read_text(),
                     zip=base64.b64encode(packed.getvalue()).decode()),
    ))
