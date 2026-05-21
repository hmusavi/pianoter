"""
Synthesize short audio from MIDI note numbers (for on-screen piano input).
"""

from __future__ import annotations

import numpy as np

from pitch_detect import NOTE_NAMES, A4_HZ


def midi_to_label(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def midi_to_hz(midi: int) -> float:
    return float(A4_HZ * 2.0 ** ((midi - 69) / 12.0))


def synthesize_notes(
    midis: list[int],
    duration_sec: float = 1.4,
    sample_rate: int = 44100,
) -> tuple[int, np.ndarray]:
    """
    Mix equal-amplitude sine tones with a simple envelope (reduces clicks).
    Returns (sample_rate, float32 mono samples).
    """
    if not midis:
        raise ValueError("midis must be non-empty")

    n = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float64)
    env = np.minimum(1.0, t * 18.0) * np.minimum(1.0, (duration_sec - t) * 10.0)
    sig = np.zeros(n, dtype=np.float64)
    for m in midis:
        f = midi_to_hz(m)
        sig += np.sin(2.0 * np.pi * f * t) * env
    peak = float(np.max(np.abs(sig))) or 1.0
    sig = (sig / peak * 0.88).astype(np.float32)
    return sample_rate, sig


def synthesize_arpeggio(
    midis: list[int],
    *,
    note_duration_sec: float = 0.26,
    gap_sec: float = 0.04,
    sample_rate: int = 44100,
) -> tuple[int, np.ndarray]:
    """
    Play each note in ascending order, one after another (arpeggio).
    Each note gets a short attack/release envelope; optional gap between notes.
    """
    if not midis:
        raise ValueError("midis must be non-empty")

    ordered = sorted(midis)
    parts: list[np.ndarray] = []
    gap_samples = int(sample_rate * gap_sec) if gap_sec > 0 else 0

    for i, m in enumerate(ordered):
        n = int(sample_rate * note_duration_sec)
        t = np.linspace(0.0, note_duration_sec, n, endpoint=False, dtype=np.float64)
        env = np.minimum(1.0, t * 28.0) * np.minimum(1.0, (note_duration_sec - t) * 14.0)
        f = midi_to_hz(m)
        seg = np.sin(2.0 * np.pi * f * t) * env
        parts.append(seg)
        if gap_samples > 0 and i < len(ordered) - 1:
            parts.append(np.zeros(gap_samples, dtype=np.float64))

    sig = np.concatenate(parts) if parts else np.array([], dtype=np.float64)
    peak = float(np.max(np.abs(sig))) or 1.0
    sig = (sig / peak * 0.88).astype(np.float32)
    return sample_rate, sig


def format_selection_labels(midis: list[int]) -> str:
    if not midis:
        return "(none)"
    return ", ".join(midi_to_label(m) for m in sorted(midis))
