"""
Pitch estimation from mono audio using FFT peak picking.
Replace or extend with autocorrelation / YIN / CREPE for production use.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

# Concert A4 reference (Hz)
A4_HZ = 440.0
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples.astype(np.float64, copy=False)
    return np.mean(samples, axis=-1).astype(np.float64)


def prepare_band_spectrum(
    samples: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """
    Hann-windowed RFFT magnitudes in ~25–5000 Hz. Returns
    (freqs_band, spectrum_band, peak_time_domain) or None if unusable.
    """
    x = _to_mono(samples)
    if x.size < 256:
        return None
    x = x - np.mean(x)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return None

    window = np.hanning(len(x))
    spectrum = np.abs(np.fft.rfft(x * window))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)

    lo_hz, hi_hz = 25.0, 5000.0
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not np.any(band):
        return None

    return freqs[band], spectrum[band], peak


def dominant_frequency_hertz(samples: np.ndarray, sample_rate: int) -> float | None:
    """
    Estimate the strongest spectral peak in a piano-relevant band (~80–5000 Hz).
    Returns None if the signal is too quiet or no clear peak is found.
    """
    prepared = prepare_band_spectrum(samples, sample_rate)
    if prepared is None:
        return None
    freqs_band, spectrum_band, peak = prepared

    peaks, props = find_peaks(spectrum_band, prominence=peak * len(samples) * 0.02)
    if peaks.size == 0:
        idx = int(np.argmax(spectrum_band))
    else:
        idx = peaks[int(np.argmax(props["prominences"]))]

    return float(freqs_band[idx])


def hz_to_note_label(freq_hz: float) -> tuple[str, float]:
    """
    Map frequency to nearest equal-tempered note name and cents offset from that note.
    """
    if freq_hz <= 0:
        return "—", 0.0

    midi = 12.0 * np.log2(freq_hz / A4_HZ) + 69.0
    midi_round = int(round(midi))
    cents = (midi - midi_round) * 100.0

    name = NOTE_NAMES[midi_round % 12]
    octave = (midi_round // 12) - 1
    return f"{name}{octave}", float(cents)


def analyze_audio(audio) -> str:
    """
    Gradio Audio passes None, a filepath, or (sample_rate, numpy_array).
    Returns a short human-readable summary.
    """
    if audio is None:
        return "Record or upload audio, then click **Detect note**."

    if isinstance(audio, (str, np.str_)):
        return "File path received; load with soundfile in a future version. Use microphone or upload for now."

    try:
        sample_rate, data = audio
    except (TypeError, ValueError):
        return "Unexpected audio format."

    sr = int(sample_rate)
    arr = np.asarray(data, dtype=np.float64)

    freq = dominant_frequency_hertz(arr, sr)
    if freq is None:
        return "Could not estimate pitch (too quiet or too short). Try again closer to the mic."

    note, cents = hz_to_note_label(freq)
    sign = "+" if cents >= 0 else ""
    return (
        f"**Estimated pitch:** ~{freq:.1f} Hz\n\n"
        f"**Nearest note:** {note} ({sign}{cents:.0f} cents)\n\n"
        f"_FFT peak method — refine with autocorrelation or a dedicated pitch tracker if needed._"
    )
