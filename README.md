# Piano note detector (Gradio)

Web UI built with [Gradio](https://www.gradio.app/): record from a microphone or upload audio and estimate the nearest **single note** or **chord** (pitch classes + common chord templates). The algorithms are **scaffolds** (FFT peaks; equal-tempered mapping). Replace `pitch_detect.py` / `chord_detect.py` with autocorrelation, chroma, or learned models for production-quality tracking.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from this directory:

```bash
cd pianoter
uv sync
```

This creates `.venv` and installs dependencies from `uv.lock`.

## Run

```bash
uv run python app.py
```

Open the local URL printed in the terminal (default `http://127.0.0.1:7860`).

## License

Add your preferred license (e.g. MIT) when you publish.
