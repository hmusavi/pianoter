"""
QWERTY (US) physical-key mapping for two chromatic octaves — uses event.code positions.

Octave 3: number row 1 2 3 4 5 6 7 8 9 0 - =
Octave 4: Q W E R T Y U I O P [ ]
"""

from __future__ import annotations

# Labels shown on buttons (what users type on a US QWERTY keyboard)
QWERTY_LABELS_OCT3: tuple[str, ...] = (
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "0",
    "-",
    "=",
)
QWERTY_LABELS_OCT4: tuple[str, ...] = (
    "q",
    "w",
    "e",
    "r",
    "t",
    "y",
    "u",
    "i",
    "o",
    "p",
    "[",
    "]",
)

# KeyboardEvent.code -> MIDI note (browser key positions)
MIDI_BY_CODE: dict[str, int] = {
    **{
        code: 48 + i
        for i, code in enumerate(
            (
                "Digit1",
                "Digit2",
                "Digit3",
                "Digit4",
                "Digit5",
                "Digit6",
                "Digit7",
                "Digit8",
                "Digit9",
                "Digit0",
                "Minus",
                "Equal",
            )
        )
    },
    **{
        code: 60 + i
        for i, code in enumerate(
            (
                "KeyQ",
                "KeyW",
                "KeyE",
                "KeyR",
                "KeyT",
                "KeyY",
                "KeyU",
                "KeyI",
                "KeyO",
                "KeyP",
                "BracketLeft",
                "BracketRight",
            )
        )
    },
}


def piano_keyboard_js() -> str:
    """
    Returns JS executed on load: keydown -> set hidden Textbox value -> Gradio input event.
    Only active when #piano-keyboard-panel is visible and focus is not in a form field.
    """
    # JSON-like object for MIDI_BY_CODE
    pairs = ", ".join(f'"{k}": {v}' for k, v in sorted(MIDI_BY_CODE.items()))
    return f"""
() => {{
    const MIDI_BY_CODE = {{{pairs}}};
    const PANEL_ID = "piano-keyboard-panel";
    const SINK_ID = "piano-midi-sink";

    function isFormField(el) {{
        if (!el || !el.tagName) return false;
        const t = el.tagName.toLowerCase();
        if (t === "textarea" || t === "select") return true;
        if (t === "input") {{
            const typ = (el.type || "").toLowerCase();
            if (typ === "button" || typ === "submit" || typ === "checkbox" || typ === "radio" || typ === "range")
                return false;
            return true;
        }}
        return el.isContentEditable;
    }}

    function pushMidi(midi) {{
        const wrap = document.getElementById(SINK_ID);
        if (!wrap) return;
        const input = wrap.querySelector("textarea") || wrap.querySelector("input");
        if (!input) return;
        input.value = String(midi);
        input.dispatchEvent(new Event("input", {{ bubbles: true }}));
    }}

    document.addEventListener("keydown", function (e) {{
        const panel = document.getElementById(PANEL_ID);
        if (!panel) return;
        const visible = panel.offsetParent !== null && window.getComputedStyle(panel).display !== "none";
        if (!visible) return;
        if (isFormField(e.target)) return;
        if (e.repeat) return;
        if (e.ctrlKey || e.metaKey || e.altKey) return;

        const midi = MIDI_BY_CODE[e.code];
        if (midi === undefined) return;

        e.preventDefault();
        pushMidi(midi);
    }}, true);
}}
"""
