"""Window-level audio measurements, independent of the genre classifier."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import fft, signal

RATE = 16000
STEP = 160
METRICS = ("brightness", "bass", "dynamics", "pulse")


def measure(samples):
    """Use real samples only. Never count padding repetitions as beats."""
    if len(samples) < 1600:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, 1024)[::STEP]
    mag = np.abs(fft.rfft(frames * np.hanning(1024).astype("float32"), axis=1))
    freq = fft.rfftfreq(1024, 1/RATE)
    power = np.square(mag)
    energy = power.sum(axis=1)
    if energy.max() < 1e-8:
        return None
    active = energy > energy.max() * 1e-4
    level = 10*np.log10(energy[active])
    spectrum = mag[active].sum(axis=0)
    brightness = (freq @ spectrum) / spectrum.sum()
    bass = power[:, freq < 200].sum() / energy.sum()
    # Peaks of positive spectral change mark attacks. Estimate a repetition rate
    # only when multiple onsets and a distinct autocorrelation peak are present.
    flux = np.maximum(np.diff(np.log1p(mag * 10), axis=0), 0).mean(1)
    onset = np.maximum(flux - np.median(flux), 0)
    bpm, pulse = None, None
    if len(samples) >= 4*RATE and onset.max() > .002:
        peaks = signal.find_peaks(onset, distance=10, prominence=onset.max()*.12)[0]
        if len(peaks) >= 5:
            x = onset - onset.mean()
            ac = signal.correlate(x,x,mode="full")[len(x)-1:]
            ac /= max(float(ac[0]),1e-10)
            candidates = signal.find_peaks(ac[:103],prominence=.045)[0]
            candidates = candidates[(candidates>=33)&(candidates<=100)]
            if len(candidates):
                lag = max(candidates, key=lambda i: ac[i] + .35*ac[2*i])
                pulse = round(max(0., float(ac[lag])), 3)
                if pulse >= .22 and ac[2*lag] >= .1:
                    bpm = round(60*RATE/STEP/int(lag))
    return dict(brightness=round(float(brightness)), bass=round(float(bass)*100,1),
                dynamics=round(float(np.percentile(level,90)-np.percentile(level,10)),1),
                pulse=pulse, bpm=bpm)


@lru_cache(maxsize=1)
def references():
    path = Path(__file__).with_name("acoustic_profiles.json")
    return json.loads(path.read_text(encoding="utf8"))["genres"] if path.exists() else {}


def describe(samples, winner, runner):
    values = measure(samples)
    if not values:
        return None
    ref = references()
    comparisons = {}
    for key in METRICS:
        if values[key] is None or winner not in ref or runner not in ref:
            continue
        a,b = ref[winner][key], ref[runner][key]
        # Avoid a match claim for negligible differences or outlying values.
        spread = max(a[2]-a[0], b[2]-b[0], .001)
        advantage = (abs(values[key]-b[1])-abs(values[key]-a[1]))/spread
        comparisons[key] = dict(first=a[1], second=b[1], closer=(
            winner if advantage >= .15 and a[0] <= values[key] <= a[2] else
            runner if advantage <= -.15 and b[0] <= values[key] <= b[2] else None))
    return dict(values=values, comparisons=comparisons)
