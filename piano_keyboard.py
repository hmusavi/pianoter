"""
HTML/SVG piano keyboard: highlight pitch classes (and optional bass) across two octaves.
"""

from __future__ import annotations

from pitch_detect import NOTE_NAMES

WHITE_PCS = frozenset({0, 2, 4, 5, 7, 9, 11})


def _is_white_pc(pc: int) -> bool:
    return pc in WHITE_PCS


def _midi_pc(midi: int) -> int:
    return midi % 12


def render_keyboard(
    active_pcs: set[int],
    bass_pc: int | None = None,
    *,
    start_midi: int = 48,
    octaves: int = 2,
) -> str:
    """
    Two octaves by default: C3 (48) through B4 (71).
    Highlights every key whose pitch class is in active_pcs; bass_pc gets a distinct stroke.
    """
    end_midi = start_midi + 12 * octaves - 1
    white_w, black_w = 26, 15
    white_h, black_h = 108, 68

    whites: list[int] = []
    blacks: list[int] = []
    for m in range(start_midi, end_midi + 1):
        if _is_white_pc(_midi_pc(m)):
            whites.append(m)
        else:
            blacks.append(m)

    white_left: dict[int, float] = {}
    x = 0.0
    for m in whites:
        white_left[m] = x
        x += white_w

    total_w = max(x, 1.0)

    # Black key sits on the bar between two whites; the semitone below a black is always white.
    black_geom: list[tuple[int, float]] = []
    for m in blacks:
        below = m - 1
        if below < start_midi:
            continue
        x0 = white_left.get(below)
        if x0 is None:
            continue
        left = x0 + 0.58 * white_w - black_w / 2
        black_geom.append((m, left))

    parts: list[str] = [
        f'<div class="piano-wrap" style="max-width:100%;overflow-x:auto;padding:8px 0;">',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w:.0f} {white_h + 28}" '
        f'style="width:100%;max-width:{total_w:.0f}px;height:auto;display:block;">',
        f'<rect x="0" y="0" width="{total_w:.0f}" height="{white_h + 28}" fill="#2d2d2d" rx="6"/>',
        f'<g transform="translate(0 10)">',
    ]

    for m in whites:
        pc = _midi_pc(m)
        active = pc in active_pcs
        is_bass = bass_pc is not None and pc == bass_pc
        fill = "#e8e8e8"
        stroke = "#444"
        sw = 1.0
        if active:
            fill = "#c8e6c9" if not is_bass else "#ffcc80"
            stroke = "#2e7d32" if not is_bass else "#e65100"
            sw = 2.5
        x0 = white_left[m]
        parts.append(
            f'<rect x="{x0:.1f}" y="0" width="{white_w}" height="{white_h}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="3"/>'
        )
        label = NOTE_NAMES[pc]
        parts.append(
            f'<text x="{x0 + white_w / 2:.1f}" y="{white_h - 8:.1f}" text-anchor="middle" '
            f'font-size="9" fill="#555" font-family="system-ui,sans-serif">{label}</text>'
        )

    for m, left in black_geom:
        pc = _midi_pc(m)
        active = pc in active_pcs
        is_bass = bass_pc is not None and pc == bass_pc
        fill = "#1a1a1a"
        stroke = "#333"
        sw = 1.0
        if active:
            fill = "#388e3c" if not is_bass else "#f57c00"
            stroke = "#c8e6c9" if not is_bass else "#fff3e0"
            sw = 2.0
        parts.append(
            f'<rect x="{left:.1f}" y="0" width="{black_w}" height="{black_h}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="2"/>'
        )

    parts.append("</g>")
    parts.append("</svg>")
    legend = (
        '<div style="font-size:12px;color:#ccc;margin-top:6px;padding:0 4px;">'
        "<span style=\"color:#c8e6c9;\">■</span> chord tone &nbsp; "
        "<span style=\"color:#ffcc80;\">■</span> bass (same pitch class in all octaves)"
        "</div>"
        if active_pcs
        else '<div style="font-size:12px;color:#888;margin-top:6px;">No notes to highlight.</div>'
    )
    parts.append(legend)
    parts.append("</div>")
    return "\n".join(parts)


def empty_keyboard_message(message: str) -> str:
    """Placeholder when there is no analysis yet."""
    return (
        f'<div class="piano-placeholder" style="padding:16px;background:#1e1e1e;border-radius:8px;'
        f'color:#aaa;font-size:14px;">{message}</div>'
    )
