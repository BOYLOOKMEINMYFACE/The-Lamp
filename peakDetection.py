"""
peakDetection.py

Detect sound peaks (e.g. bird song notes) in every .mp3 in a folder and
export one CSV per file with the columns:

    time_s, frequency_hz, intensity_db, prominence_db

  time_s        time of the peak in seconds
  frequency_hz  dominant frequency at that moment (within the bird band)
  intensity_db  loudness in dB relative to the loudest point in the file (0 dB = loudest)
  prominence_db how far the peak rises above its surrounding valleys (dB)

Usage:
    python peakDetection.py                      # asks you to type the folder
    python peakDetection.py birdSoundData
    python peakDetection.py birdSoundData --min-prominence 12 --fmin 1500 --fmax 9000

Each CSV is written next to its .mp3 as  peaks_<filename>.csv

Requires:  pip install librosa scipy numpy pandas
(mp3 decoding needs ffmpeg or a recent libsndfile; librosa handles this.)
"""

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import find_peaks


def detect_peaks(
    path,
    sr=44100,
    n_fft=2048,
    hop_length=512,
    fmin=1000.0,
    fmax=10000.0,
    min_prominence_db=10.0,
    min_separation_s=0.08,
    min_intensity_db=-40.0,
    smooth_frames=3,
):
    """Return a DataFrame of peaks for one audio file."""
    y, sr = librosa.load(path, sr=sr, mono=True)

    # Magnitude spectrogram -> dB relative to the loudest bin in the file
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)

    # Keep only the bird frequency band (drops wind/traffic rumble and hiss)
    band = (freqs >= fmin) & (freqs <= fmax)
    band_db = S_db[band, :]
    band_freqs = freqs[band]

    # Intensity envelope: loudest bin in the band for each frame
    envelope = band_db.max(axis=0)
    if smooth_frames > 1:
        kernel = np.ones(smooth_frames) / smooth_frames
        envelope = np.convolve(envelope, kernel, mode="same")

    distance = max(1, int(round(min_separation_s * sr / hop_length)))
    peak_idx, props = find_peaks(
        envelope,
        prominence=min_prominence_db,
        distance=distance,
        height=min_intensity_db,
    )

    rows = []
    for i, prom in zip(peak_idx, props["prominences"]):
        f_bin = band_db[:, i].argmax()
        rows.append(
            {
                "time_s": round(float(times[i]), 3),
                "frequency_hz": round(float(band_freqs[f_bin]), 1),
                "intensity_db": round(float(band_db[f_bin, i]), 1),
                "prominence_db": round(float(prom), 1),
            }
        )

    return pd.DataFrame(rows, columns=["time_s", "frequency_hz", "intensity_db", "prominence_db"])


def main():
    p = argparse.ArgumentParser(description="Detect bird-sound peaks in .mp3 files and export CSVs.")
    p.add_argument("folder", nargs="?", default=None,
                   help="Folder containing .mp3 files (if omitted, you'll be asked to type it)")
    p.add_argument("--fmin", type=float, default=1000.0, help="Lowest frequency to consider (Hz)")
    p.add_argument("--fmax", type=float, default=10000.0, help="Highest frequency to consider (Hz)")
    p.add_argument("--min-prominence", type=float, default=10.0, help="Minimum peak prominence (dB)")
    p.add_argument("--min-separation", type=float, default=0.08, help="Minimum time between peaks (s)")
    p.add_argument("--min-intensity", type=float, default=-40.0,
                   help="Ignore peaks quieter than this (dB relative to file max)")
    p.add_argument("--out", default=None,
                   help="Optional output folder; by default each CSV goes next to its .mp3")
    args = p.parse_args()

    folder_str = args.folder
    while True:
        if not folder_str:
            folder_str = input("Enter the folder with the .mp3 files: ")
        # Strip quotes/spaces left over from drag-and-drop or copy-paste
        folder = Path(folder_str.strip().strip("'\"")).expanduser()
        if folder.is_dir():
            break
        print(f"  ! '{folder}' is not a folder. Try again.")
        folder_str = None

    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() == ".mp3")
    if not files:
        print(f"No .mp3 files found in {folder}")
        return

    for f in files:
        try:
            df = detect_peaks(
                f,
                fmin=args.fmin,
                fmax=args.fmax,
                min_prominence_db=args.min_prominence,
                min_separation_s=args.min_separation,
                min_intensity_db=args.min_intensity,
            )
        except Exception as e:
            print(f"  ! Skipped {f.name}: {e}")
            continue

        out_dir = Path(args.out) if args.out else f.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"peaks_{f.stem}.csv"
        df.to_csv(out_path, index=False)
        print(f"{f.name}: {len(df)} peaks -> {out_path}")


if __name__ == "__main__":
    main()