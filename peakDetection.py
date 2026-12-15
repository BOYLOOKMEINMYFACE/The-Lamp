"""
peakDetection.py

Detect sound peaks (e.g. bird song notes) in one sound file.

    from peakDetection import PeakDetection

    peaks = PeakDetection("birdSoundData/song.mp3").detect()
    # [(time_s, frequency_hz, intensity_db, prominence_db), ...]

  time_s        time of the peak in seconds
  frequency_hz  dominant frequency at that moment (within the bird band)
  intensity_db  loudness in dB relative to the loudest point in the file (0 dB = loudest)
  prominence_db how far the peak rises above its surrounding valleys (dB)

Usage from the terminal (prints the peaks):
    python peakDetection.py                      # asks you to type the file
    python peakDetection.py birdSoundData/song.mp3

Requires:  pip install librosa scipy numpy
(mp3 decoding needs ffmpeg or a recent libsndfile; librosa handles this.)
"""

import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks


class PeakDetection:
    """Detects the peaks in a single sound file."""

    def __init__(
        self,
        path,
        sr=44100,
        n_fft=2048,
        hop_length=512,
        fmin=1000.0,              # lowest frequency to consider (Hz)
        fmax=10000.0,             # highest frequency to consider (Hz)
        min_prominence_db=10.0,   # minimum peak prominence (dB)
        min_separation_s=0.08,    # minimum time between peaks (s)
        min_intensity_db=-40.0,   # ignore peaks quieter than this (dB relative to file max)
        smooth_frames=3,
    ):
        self.path = Path(path)
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.fmin = fmin
        self.fmax = fmax
        self.min_prominence_db = min_prominence_db
        self.min_separation_s = min_separation_s
        self.min_intensity_db = min_intensity_db
        self.smooth_frames = smooth_frames

    def detect(self):
        """Return [(time_s, frequency_hz, intensity_db, prominence_db), ...] in time order."""
        times, band_freqs, band_db = self._band_spectrogram()

        # Intensity envelope: loudest bin in the band for each frame
        envelope = band_db.max(axis=0)
        if self.smooth_frames > 1:
            kernel = np.ones(self.smooth_frames) / self.smooth_frames
            envelope = np.convolve(envelope, kernel, mode="same")

        distance = max(1, int(round(self.min_separation_s * self.sr / self.hop_length)))
        peak_idx, props = find_peaks(
            envelope,
            prominence=self.min_prominence_db,
            distance=distance,
            height=self.min_intensity_db,
        )

        peaks = []
        for i, prom in zip(peak_idx, props["prominences"]):
            f_bin = band_db[:, i].argmax()
            peaks.append(
                (
                    round(float(times[i]), 3),
                    round(float(band_freqs[f_bin]), 1),
                    round(float(band_db[f_bin, i]), 1),
                    round(float(prom), 1),
                )
            )
        return peaks

    def _band_spectrogram(self):
        """Load the file and return (times, freqs, dB spectrogram) within the bird band."""
        y, _ = librosa.load(self.path, sr=self.sr, mono=True)

        # Magnitude spectrogram -> dB relative to the loudest bin in the file
        S = np.abs(librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length))
        S_db = librosa.amplitude_to_db(S, ref=np.max)

        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        times = librosa.frames_to_time(
            np.arange(S.shape[1]), sr=self.sr, hop_length=self.hop_length
        )

        # Keep only the bird frequency band (drops wind/traffic rumble and hiss)
        band = (freqs >= self.fmin) & (freqs <= self.fmax)
        return times, freqs[band], S_db[band, :]


if __name__ == "__main__":
    file_str = sys.argv[1] if len(sys.argv) > 1 else input("Enter the sound file: ")
    # Strip quotes/spaces left over from drag-and-drop or copy-paste
    file_path = Path(file_str.strip().strip("'\"")).expanduser()
    if not file_path.is_file():
        sys.exit(f"'{file_path}' is not a file.")

    for peak in PeakDetection(file_path).detect():
        print(peak)
