"""
Gradio app: microphone or on-screen piano → single-note or chord analysis.
"""

from __future__ import annotations

import gradio as gr

from chord_detect import analyze_chord_audio
from piano_keyboard import empty_keyboard_message
from pitch_detect import NOTE_NAMES, analyze_audio
from qwerty_piano import (
    QWERTY_LABELS_OCT3,
    QWERTY_LABELS_OCT4,
    piano_keyboard_js,
)
from synth_audio import format_selection_labels, synthesize_arpeggio, synthesize_notes


def _resolve_audio(
    input_mode: str,
    mic_audio,
    selected_midis: list[int],
) -> object:
    if input_mode == "Microphone":
        return mic_audio
    if not selected_midis:
        return None
    return synthesize_notes(sorted(selected_midis))


def _run_detect_note(input_mode: str, mic_audio, selected_midis: list[int]) -> str:
    if input_mode == "Piano keyboard" and not selected_midis:
        return (
            "Select notes on the piano (enable **Chord mode** for multiple keys), "
            "then click **Detect note**."
        )
    return analyze_audio(_resolve_audio(input_mode, mic_audio, selected_midis))


def _run_detect_chord(input_mode: str, mic_audio, selected_midis: list[int]):
    if input_mode == "Piano keyboard" and not selected_midis:
        return (
            "Select notes on the piano (enable **Chord mode** to stack a chord), "
            "then click **Detect chord**.",
            empty_keyboard_message("No notes selected."),
        )
    return analyze_chord_audio(_resolve_audio(input_mode, mic_audio, selected_midis))


def _press_key(midi: int, chord_mode: bool, selected: list[int]) -> tuple[list[int], str]:
    selected = list(selected or [])
    if chord_mode:
        if midi in selected:
            selected = [x for x in selected if x != midi]
        else:
            selected = sorted(selected + [midi])
    else:
        selected = [midi]
    return selected, format_selection_labels(selected)


def _clear_keys() -> tuple[list[int], str]:
    return [], "(none)"


def _play_keys(selected: list[int], play_mode: str):
    if not selected:
        return None
    ordered = sorted(selected)
    if play_mode == "Arpeggio":
        sr, data = synthesize_arpeggio(ordered)
    else:
        sr, data = synthesize_notes(ordered)
    return (sr, data)


def _toggle_input_mode(mode: str):
    is_mic = mode == "Microphone"
    return gr.update(visible=is_mic), gr.update(visible=not is_mic)


def _handle_midi_sink(raw: str, chord_mode: bool, selected: list[int]):
    """Fired when JS sets the hidden textbox to a MIDI note number."""
    selected = list(selected or [])
    if raw is None:
        return selected, format_selection_labels(selected), gr.update()
    s = str(raw).strip()
    if not s:
        return selected, format_selection_labels(selected), gr.update()
    if not s.isdigit():
        return selected, format_selection_labels(selected), gr.update(value="")
    midi = int(s)
    if not 0 <= midi <= 127:
        return selected, format_selection_labels(selected), gr.update(value="")
    new_sel, label = _press_key(midi, chord_mode, selected)
    return new_sel, label, gr.update(value="")


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Piano note detector") as demo:
        gr.Markdown(
            "# Piano note & chord detector\n"
            "Choose **Microphone** or **Piano keyboard**, then use the tabs for **single note** or **chord** analysis. "
            "**Play mode** controls preview only; **Detect** always analyzes notes **together** (synthesized chord)."
        )
        input_mode = gr.Radio(
            choices=["Microphone", "Piano keyboard"],
            value="Microphone",
            label="Input source",
        )

        with gr.Column(visible=True) as mic_col:
            mic_audio = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Microphone or audio file",
            )

        with gr.Column(visible=False, elem_id="piano-keyboard-panel") as piano_col:
            gr.Markdown(
                "**On-screen piano:** click a button or use the **QWERTY** keys printed on each button "
                "(US layout: number row = octave 3, `q`…`]` row = octave 4). "
                "Keys are ignored while you type in a text field. "
                "Turn on **Chord mode** to toggle multiple notes; otherwise the last note replaces the selection."
            )
            chord_mode = gr.Checkbox(
                label="Chord mode (multiple notes)",
                value=False,
            )
            midi_sink = gr.Textbox(
                value="",
                elem_id="piano-midi-sink",
                visible=False,
                show_label=False,
            )
            selected_state = gr.State([])
            selection_display = gr.Textbox(
                label="Current selection",
                interactive=False,
                value="(none)",
            )
            play_mode = gr.Radio(
                choices=["Together", "Arpeggio"],
                value="Together",
                label="Play mode",
                info="Together: all selected notes at once. Arpeggio: notes in order, low to high.",
            )
            for oct_label, key_labels in (
                (3, QWERTY_LABELS_OCT3),
                (4, QWERTY_LABELS_OCT4),
            ):
                keys_str = " ".join(key_labels)
                gr.Markdown(f"**Octave {oct_label}** — keyboard keys: `{keys_str}`")
                with gr.Row():
                    for pc in range(12):
                        midi = 12 * (oct_label + 1) + pc
                        key_letter = key_labels[pc]
                        label = f"{NOTE_NAMES[pc]}{oct_label}\n⌨ {key_letter}"
                        key_btn = gr.Button(label, size="sm", min_width=52)
                        key_btn.click(
                            fn=lambda cm, sel, m=midi: _press_key(m, cm, sel),
                            inputs=[chord_mode, selected_state],
                            outputs=[selected_state, selection_display],
                        )

            with gr.Row():
                clear_btn = gr.Button("Clear selection")
                play_btn = gr.Button("Play selection")
            preview_audio = gr.Audio(
                label="Preview",
                type="numpy",
                interactive=False,
            )

            midi_sink.input(
                fn=_handle_midi_sink,
                inputs=[midi_sink, chord_mode, selected_state],
                outputs=[selected_state, selection_display, midi_sink],
            )

            clear_btn.click(fn=_clear_keys, outputs=[selected_state, selection_display])
            play_btn.click(
                fn=_play_keys,
                inputs=[selected_state, play_mode],
                outputs=[preview_audio],
            )

        input_mode.change(
            fn=_toggle_input_mode,
            inputs=[input_mode],
            outputs=[mic_col, piano_col],
        )

        with gr.Tabs():
            with gr.Tab("Single note"):
                detect_note = gr.Button("Detect note", variant="primary")
                out_note = gr.Markdown(label="Result")
                detect_note.click(
                    fn=_run_detect_note,
                    inputs=[input_mode, mic_audio, selected_state],
                    outputs=[out_note],
                )
            with gr.Tab("Chord"):
                detect_chord = gr.Button("Detect chord", variant="primary")
                out_chord = gr.Markdown(label="Result")
                piano_html = gr.HTML(
                    label="Detected chord (keyboard)",
                    value='<div style="color:#888;font-size:13px;">Detect a chord to see highlighted keys.</div>',
                )
                detect_chord.click(
                    fn=_run_detect_chord,
                    inputs=[input_mode, mic_audio, selected_state],
                    outputs=[out_chord, piano_html],
                )

        demo.load(
            fn=None,
            inputs=None,
            outputs=None,
            js=piano_keyboard_js(),
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
