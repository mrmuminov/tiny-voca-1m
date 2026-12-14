"""Buzz diagnostics: periodic energy where speech should be noisy.

A source-filter voice sounds buzzy when the pulse train leaks into sounds that
are noise in natural speech (voiceless consonants, the upper band of vowels).
Three numbers per utterance, each computed the same way for generated audio
(predicted durations) and for the recording (annotated durations), so the gap
between them is the measure:

* ``unvoiced_periodicity``: mean normalized autocorrelation peak (pitch-lag
  range) in frames of voiceless consonants. Noise is near 0, a pulse train
  near 1. Higher than the recording = buzz in s, sh, x, h, t, k, ...
* ``vowel_hf_flatness``: mean spectral flatness of 4-11 kHz in vowel frames.
  Natural voices are fairly noisy up there; a pure harmonic comb is not.
  Lower than the recording = metallic, buzzy top end.
* ``vowel_hf_cpp``: cepstral peak prominence (dB) of the 2-8 kHz band in
  vowel frames: how strongly periodic the high band is. Higher than the
  recording = buzz.

Only numpy; frame i is centred on sample ``i * hop`` like the model's.
"""

import numpy as np

VOICELESS_CONSONANTS = frozenset(("p", "t", "k", "q", "f", "s", "ʃ", "χ", "h", "tʃ", "ts"))
WINDOW = 1024
LAGS = (40, 480)            # 50-600 Hz at 24 kHz


def frame_owners(symbols, durations):
    """Token symbol of every frame."""
    return [s for s, d in zip(symbols, durations) for _ in range(int(d))]


def _windows(wave, frames, hop, size=WINDOW):
    padded = np.pad(np.asarray(wave, dtype=np.float64), (size // 2, size // 2 + hop))
    return np.stack([padded[i * hop:i * hop + size] for i in frames]) if len(frames) else np.zeros((0, size))


def periodicity(windows, lags=LAGS):
    """Normalized autocorrelation peak per window (0 = noise, 1 = periodic)."""
    if not len(windows):
        return np.zeros(0)
    x = windows - windows.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(x * np.hanning(x.shape[1]), n=2 * x.shape[1])
    r = np.fft.irfft(np.abs(spectrum) ** 2)[:, :x.shape[1]]
    # Unbias for the window's shrinking overlap so long lags are not penalized.
    w = np.hanning(x.shape[1])
    overlap = np.correlate(w * w, w * w, mode="full")[x.shape[1] - 1:]
    r = r / np.maximum(overlap / overlap[0], 1e-3)
    peak = r[:, lags[0]:lags[1]].max(axis=1)
    return np.clip(peak / np.maximum(r[:, 0], 1e-12), 0.0, 1.0)


def _band_power(windows, rate, low, high):
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(windows.shape[1]), axis=1)) ** 2
    freqs = np.fft.rfftfreq(windows.shape[1], 1 / rate)
    band = (freqs >= low) & (freqs <= high)
    return spectrum[:, band] + 1e-12


def flatness(windows, rate, low=4000, high=11000):
    """Spectral flatness (geometric / arithmetic mean power) of one band."""
    if not len(windows):
        return np.zeros(0)
    power = _band_power(windows, rate, low, high)
    return np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)


def cpp(windows, rate, low=2000, high=8000, f0_range=(50, 600)):
    """Cepstral peak prominence (dB) of a band: peak over the regression line
    of the cepstrum in the quefrency range of the pitch."""
    if not len(windows):
        return np.zeros(0)
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(windows.shape[1]), axis=1)) ** 2
    freqs = np.fft.rfftfreq(windows.shape[1], 1 / rate)
    log_power = 10 * np.log10(spectrum + 1e-12)
    log_power[:, (freqs < low) | (freqs > high)] = np.median(log_power[:, (freqs >= low) & (freqs <= high)], axis=1, keepdims=True)
    cepstrum = np.abs(np.fft.irfft(log_power, axis=1))
    quefrency = np.arange(cepstrum.shape[1]) / rate
    keep = (quefrency >= 1 / f0_range[1]) & (quefrency <= 1 / f0_range[0])
    q, c = quefrency[keep], cepstrum[:, keep]
    slope, intercept = np.polyfit(q, c.T, 1)
    peak = c.argmax(axis=1)
    rows = np.arange(len(c))
    return c[rows, peak] - (slope * q[peak] + intercept)


def buzz_metrics(wave, symbols, durations, rate, hop, vowels):
    owners = frame_owners(symbols, durations)
    unvoiced = [i for i, s in enumerate(owners) if s in VOICELESS_CONSONANTS]
    voiced = [i for i, s in enumerate(owners) if s in vowels]

    def mean(values):
        return round(float(np.mean(values)), 4) if len(values) else None
    vowel_windows = _windows(wave, voiced, hop)
    return {"unvoiced_periodicity": mean(periodicity(_windows(wave, unvoiced, hop))),
            "vowel_hf_flatness": mean(flatness(vowel_windows, rate)),
            "vowel_hf_cpp": mean(cpp(vowel_windows, rate)),
            "unvoiced_frames": len(unvoiced), "vowel_frames": len(voiced)}
