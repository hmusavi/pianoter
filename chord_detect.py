"""
Chord estimation from multiple spectral peaks (pitch-class set + common templates).
Heuristic only — harmonics and noise can confuse simple FFT peak picking.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from piano_keyboard import empty_keyboard_message, render_keyboard
from pitch_detect import NOTE_NAMES, A4_HZ, prepare_band_spectrum

# (interval set from root, human-readable quality without root, short id for inversion/scale helpers)
_CHORD_TEMPLATES: list[tuple[frozenset[int], str, str]] = [
    (frozenset({0, 4, 7}), "major", "maj"),
    (frozenset({0, 3, 7}), "minor", "min"),
    (frozenset({0, 3, 6}), "diminished", "dim"),
    (frozenset({0, 4, 8}), "augmented", "aug"),
    (frozenset({0, 5, 7}), "sus4", "sus4"),
    (frozenset({0, 2, 7}), "sus2", "sus2"),
    (frozenset({0, 4, 7, 11}), "major 7", "maj7"),
    (frozenset({0, 4, 7, 10}), "dominant 7", "7"),
    (frozenset({0, 3, 7, 10}), "minor 7", "m7"),
    (frozenset({0, 3, 6, 10}), "half-diminished 7 (minor 7 flat 5)", "m7b5"),
]


def _hz_to_midi(freq_hz: float) -> int:
    return int(round(12.0 * np.log2(freq_hz / A4_HZ) + 69.0))


def _prominence_floor(peak_td: float, n_samples: int, spectrum_band: np.ndarray) -> float:
    return max(peak_td * n_samples * 0.008, float(np.max(spectrum_band)) * 0.01)


def _peak_candidates(
    freqs_band: np.ndarray,
    spectrum_band: np.ndarray,
    peak_td: float,
    n_samples: int,
) -> list[tuple[float, float]]:
    prom = _prominence_floor(peak_td, n_samples, spectrum_band)
    peaks, _props = find_peaks(spectrum_band, prominence=prom)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(spectrum_band))])
    return [(float(spectrum_band[i]), float(freqs_band[i])) for i in peaks]


def _pitch_classes_from_spectrum(
    freqs_band: np.ndarray,
    spectrum_band: np.ndarray,
    peak_td: float,
    n_samples: int,
    max_classes: int = 6,
) -> list[int]:
    """Pick spectral peaks, map to pitch classes (dedupe), strongest first."""
    candidates = _peak_candidates(freqs_band, spectrum_band, peak_td, n_samples)
    candidates.sort(key=lambda t: t[0], reverse=True)

    seen: set[int] = set()
    ordered: list[int] = []
    for _mag, f_hz in candidates[:24]:
        if f_hz <= 0:
            continue
        pc = _hz_to_midi(f_hz) % 12
        if pc not in seen:
            seen.add(pc)
            ordered.append(pc)
        if len(ordered) >= max_classes:
            break
    return ordered


def _bass_pitch_class(
    freqs_band: np.ndarray,
    spectrum_band: np.ndarray,
    peak_td: float,
    n_samples: int,
    allowed_pcs: set[int],
) -> tuple[float, int] | None:
    """
    Lowest-frequency peak whose pitch class is in allowed_pcs (chord tones).
    Used for inversion (bass note).
    """
    candidates = _peak_candidates(freqs_band, spectrum_band, peak_td, n_samples)
    by_freq = sorted(candidates, key=lambda t: t[1])
    for _mag, f_hz in by_freq:
        if f_hz <= 0:
            continue
        pc = _hz_to_midi(f_hz) % 12
        if pc in allowed_pcs:
            return f_hz, pc
    return None


def _match_chord(pitch_classes: list[int]) -> tuple[int, frozenset[int], str, str] | None:
    """
    Returns (root_pc, template_intervals, quality_phrase, quality_id) or None.
    quality_phrase: e.g. "major", "dominant 7" for display.
    """
    pcs = set(pitch_classes)
    if len(pcs) < 2:
        return None
    for root in range(12):
        rel = frozenset((p - root) % 12 for p in pcs)
        for template, quality, qid in _CHORD_TEMPLATES:
            if rel == template:
                return root, template, quality, qid
    return None


def _inversion_label(template: frozenset[int], bass_offset_from_root: int) -> str:
    """
    bass_offset_from_root = (bass_pc - root_pc) % 12.
    """
    intervals = sorted(template)
    if bass_offset_from_root not in template:
        return (
            f"unclear (lowest detected bass {NOTE_NAMES[bass_offset_from_root]} "
            f"does not match a simple chord tone in this template)"
        )
    idx = intervals.index(bass_offset_from_root)
    if len(intervals) == 3:
        names = ("root position", "1st inversion", "2nd inversion")
    elif len(intervals) == 4:
        names = ("root position", "1st inversion", "2nd inversion", "3rd inversion")
    else:
        names = tuple(f"voicing {i + 1}" for i in range(len(intervals)))
    bass_role = _bass_role_name(template, bass_offset_from_root)
    return f"{names[idx]} — {bass_role}"


def _bass_role_name(template: frozenset[int], offset: int) -> str:
    """Describe which chord tone is in the bass (e.g. third in the bass)."""
    if offset == 0:
        return "root in the bass"
    if template == frozenset({0, 4, 7}) or template == frozenset({0, 3, 7}):
        if offset in (3, 4):
            return "third in the bass"
        if offset in (7,):
            return "fifth in the bass"
    if len(template) == 4 and offset in (10, 11):
        return "seventh in the bass"
    if template == frozenset({0, 5, 7}) and offset == 5:
        return "fourth in the bass"
    if template == frozenset({0, 2, 7}) and offset == 2:
        return "second in the bass"
    if offset in (6, 8):
        return "chord tone in the bass"
    return "chord tone in the bass"


def _chord_symbol(root_pc: int, quality_id: str) -> str:
    """Spelled chord symbol (ASCII-friendly)."""
    r = NOTE_NAMES[root_pc]
    sym = {
        "maj": f"{r}",
        "min": f"{r}m",
        "dim": f"{r}dim",
        "aug": f"{r}aug",
        "sus4": f"{r}sus4",
        "sus2": f"{r}sus2",
        "maj7": f"{r}maj7",
        "7": f"{r}7",
        "m7": f"{r}m7",
        "m7b5": f"{r}m7b5",
    }.get(quality_id, f"{r} ({quality_id})")
    return sym


def _scale_context(root_pc: int, template: frozenset[int], quality_id: str) -> list[str]:
    """
    Diatonic context: which major/natural-minor scales contain this chord in common roles.
    Lines are markdown fragments (no leading bullet here).
    """
    rname = NOTE_NAMES[root_pc]
    lines: list[str] = []

    if template == frozenset({0, 4, 7}) and quality_id == "maj":
        lines.append(
            f"**{rname} major scale:** built from degrees **1 – 3 – 5** (tonic triad **I**)."
        )
        iv_key = NOTE_NAMES[(root_pc - 5) % 12]
        v_key = NOTE_NAMES[(root_pc - 7) % 12]
        lines.append(
            f"Also **IV** in **{iv_key} major** and **V** in **{v_key} major** (same pitch classes)."
        )
        return lines

    if template == frozenset({0, 3, 7}) and quality_id == "min":
        lines.append(
            f"**{rname} natural minor (Aeolian):** tonic triad **i**."
        )
        vi_key = NOTE_NAMES[(root_pc - 9) % 12]
        ii_key = NOTE_NAMES[(root_pc - 2) % 12]
        lines.append(
            f"Also **vi** in **{vi_key} major** and **ii** in **{ii_key} major**."
        )
        return lines

    if template == frozenset({0, 4, 7, 11}) and quality_id == "maj7":
        lines.append(
            f"**{rname} major scale:** **Imaj7** (major 7 on the tonic)."
        )
        return lines

    if template == frozenset({0, 4, 7, 10}) and quality_id == "7":
        dom_key = NOTE_NAMES[(root_pc - 7) % 12]
        lines.append(
            f"**{dom_key} major scale:** **V7** (dominant 7 on the fifth degree)."
        )
        lines.append(f"Blues / mixed contexts: often used as **{rname}7** on its own.")
        return lines

    if template == frozenset({0, 3, 7, 10}) and quality_id == "m7":
        lines.append(
            f"**{rname} natural minor / Dorian on {rname}:** common **im7** or **iim7** in nearby keys."
        )
        return lines

    if template == frozenset({0, 3, 6}) and quality_id == "dim":
        lines.append(
            f"**{rname} harmonic minor scale:** **vii°** (leading-tone diminished)."
        )
        return lines

    if template == frozenset({0, 4, 8}) and quality_id == "aug":
        lines.append(
            f"**Augmented triad** on **{rname}** — not diatonic to a single major scale; common in chromatic / borrowed harmony."
        )
        return lines

    if template in (frozenset({0, 5, 7}), frozenset({0, 2, 7})):
        lines.append(
            f"**Sus chord** on **{rname}** — often resolves to **{rname} major** or **{rname} minor**."
        )
        return lines

    if template == frozenset({0, 3, 6, 10}) and quality_id == "m7b5":
        lines.append(
            f"**{rname} Locrian / {NOTE_NAMES[(root_pc - 2) % 12]} minor:** **iim7♭5** (half-diminished) in a major key."
        )
        return lines

    lines.append("See **pitch classes** above; extended or altered chords have multiple scale contexts.")
    return lines


def _pitch_class_names_sorted(pitch_classes: list[int]) -> str:
    unique = sorted(set(pitch_classes))
    return ", ".join(NOTE_NAMES[p] for p in unique)


def analyze_chord_audio(audio) -> tuple[str, str]:
    """
    Gradio Audio: None, or (sample_rate, numpy_array).
    Returns (markdown, piano_keyboard_html).
    """
    idle_kb = empty_keyboard_message(
        "Record or upload audio, then click <strong>Detect chord</strong>."
    )

    if audio is None:
        return "Record or upload audio, then click **Detect chord**.", idle_kb

    if isinstance(audio, (str, np.str_)):
        return "File path received; use microphone or upload for now.", idle_kb

    try:
        sample_rate, data = audio
    except (TypeError, ValueError):
        return "Unexpected audio format.", idle_kb

    sr = int(sample_rate)
    arr = np.asarray(data, dtype=np.float64)

    prepared = prepare_band_spectrum(arr, sr)
    if prepared is None:
        return (
            "Could not analyze (too quiet or too short). Try again closer to the mic.",
            empty_keyboard_message("No usable audio for the keyboard."),
        )

    freqs_band, spectrum_band, peak_td = prepared
    pcs = _pitch_classes_from_spectrum(
        freqs_band, spectrum_band, peak_td, n_samples=arr.size
    )
    if len(pcs) < 2:
        return (
            "**Chord:** need at least two distinct pitch classes.\n\n"
            "_Play several notes together, or try a clearer take._",
            empty_keyboard_message("Need at least two distinct notes to highlight keys."),
        )

    matched = _match_chord(pcs)
    notes_line = _pitch_class_names_sorted(pcs)

    lines: list[str] = [
        "**Pitch classes (strongest first):** " + ", ".join(NOTE_NAMES[p] for p in pcs),
        "",
        f"**Notes (sorted):** {notes_line}",
        "",
    ]

    def keyboard_for_pcs(key_pcs: set[int], bass_pc: int | None) -> str:
        return render_keyboard(key_pcs, bass_pc)

    if matched is None:
        lines.extend(
            [
                "**Chord name / scale:** no standard template matched — see notes above.",
                "",
                "_Multi-peak FFT — harmonics may add false notes; use chroma/HPSS for production._",
            ]
        )
        bass_u = _bass_pitch_class(
            freqs_band,
            spectrum_band,
            peak_td,
            n_samples=arr.size,
            allowed_pcs=set(pcs),
        )
        bpc = bass_u[1] if bass_u else None
        return "\n".join(lines), keyboard_for_pcs(set(pcs), bpc)

    root_pc, template, quality, quality_id = matched
    symbol = _chord_symbol(root_pc, quality_id)
    allowed = {root_pc} | {(root_pc + i) % 12 for i in template}

    bass = _bass_pitch_class(
        freqs_band, spectrum_band, peak_td, n_samples=arr.size, allowed_pcs=allowed
    )
    if bass is None:
        lowest = min(
            _peak_candidates(freqs_band, spectrum_band, peak_td, arr.size),
            key=lambda t: t[1],
        )
        bass_pc = _hz_to_midi(lowest[1]) % 12
        bass_note = NOTE_NAMES[bass_pc]
        lines.append(
            f"**Warning:** could not tie bass to chord tones; using lowest peak as **{bass_note}** (may be wrong if harmonics dominate)."
        )
    else:
        _bass_hz, bass_pc = bass

    offset = (bass_pc - root_pc) % 12
    inv = _inversion_label(template, offset)
    root_name = NOTE_NAMES[root_pc]

    lines.extend(
        [
            "### Chord name",
            f"**Symbol:** `{symbol}`  ·  **Quality:** {quality}",
            f"**Full name:** **{root_name} {quality}**, **{inv}**",
            "",
            "### Scale context (diatonic associations)",
        ]
    )
    for line in _scale_context(root_pc, template, quality_id):
        lines.append(f"- {line}")

    lines.append("")
    lines.append(
        "_FFT multi-peak heuristic — bass and chord identity can be wrong with noise or dense harmony._"
    )
    kb = keyboard_for_pcs(allowed, bass_pc)
    return "\n".join(lines), kb
