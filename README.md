# Transformer Decoder from Scratch

An educational, step-by-step implementation of a GPT-style transformer decoder in a single Jupyter notebook. Every component is built from first principles with PyTorch, explained in plain language, and visualised with matplotlib.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## What's Inside

The notebook walks through every building block of the transformer decoder architecture:

| Section | What You'll Learn |
|---|---|
| Token Embeddings | How token IDs become dense vectors |
| Positional Encoding | Sinusoidal patterns that encode token order |
| Scaled Dot-Product Attention | The core Q·K→V mechanism, step by step |
| Causal Masking | Why and how we prevent the model from seeing future tokens |
| Multi-Head Attention | Running attention in parallel subspaces |
| Feed-Forward Network | Position-wise processing with GELU activation |
| Layer Normalisation | Stabilising activations for training |
| Decoder Block | Residual connections tying it all together |
| Full Model | Stacking blocks into a complete language model |
| Training | Next-token prediction on Shakespeare |
| Text Generation | Autoregressive sampling with temperature and top-k |
| Attention Visualisation | Inspecting learned attention patterns across layers and heads |

Every section includes **visualisations** — heatmaps of attention weights, positional encodings, activation functions, training curves, and token probability distributions.

## Environment Setup

### Prerequisites

- **OS:** Ubuntu 22.04+ (or any modern Linux — also works on macOS/Windows)
- **Python:** 3.10 or newer
- **Editor:** VSCode with the [Jupyter extension](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) (recommended)

### Clone the repo

```bash
git clone https://github.com/<your-username>/transformer-decoder.git
cd transformer-decoder
```

### Option A: uv (recommended)

[uv](https://docs.astral.sh/uv/) is a fast Python package and project manager. It handles virtual environments and dependency installation in a single step.

**1. Install uv** (if you don't have it):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

After installation, restart your shell or run `source $HOME/.local/bin/env` so the `uv` command is available.

**2. Create a virtual environment and install dependencies:**

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

That's it — `uv pip install` is a drop-in replacement for `pip install`, typically 10–100× faster.

**Alternatively**, you can skip the manual venv step entirely and let uv manage everything with `uv run`:

```bash
uv run --with torch --with numpy --with matplotlib --with ipykernel jupyter notebook transformer_decoder.ipynb
```

### Option B: pip + venv

The standard approach using built-in Python tooling.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Notebook

#### In VSCode (recommended)

1. Open the project folder in VSCode
2. Open `transformer_decoder.ipynb`
3. VSCode will prompt you to select a kernel — choose the Python interpreter from your `.venv`:
   - Click **Select Kernel** in the top-right of the notebook
   - Choose **Python Environments** → `.venv (Python 3.x.x)`
   - If it doesn't appear, click **Enter Interpreter Path** and browse to `.venv/bin/python`
4. Click **Run All** (or step through cells one at a time with `Shift+Enter`)

> **Tip:** If VSCode doesn't detect the Jupyter kernel, make sure `ipykernel` is installed in the venv — it's included in `requirements.txt`.

#### From the command line

```bash
source .venv/bin/activate
jupyter notebook transformer_decoder.ipynb
```

Or with uv (no activation needed):

```bash
uv run jupyter notebook transformer_decoder.ipynb
```

### Verifying the setup

Run this quick check to confirm everything is installed correctly:

```bash
source .venv/bin/activate
python3 -c "import torch; import numpy; import matplotlib; print(f'torch={torch.__version__}, numpy={numpy.__version__}, matplotlib={matplotlib.__version__}'); print('All dependencies OK')"
```

### Notes

- **No GPU required** — the model is intentionally small (~100K parameters) and trains in under a minute on CPU.
- If you have a CUDA-capable GPU, PyTorch will detect and use it automatically.
- On Ubuntu, you may need `python3-venv` installed: `sudo apt install python3-venv`.

## Architecture

```
Token IDs
   │
   ▼
Token Embedding ──► + Positional Encoding
   │
   ▼
┌──────────────────────────────┐
│  Decoder Block  (×N)         │
│  ┌─────────────────────────┐ │
│  │ LayerNorm               │ │
│  │ Multi-Head Attention    │ │ ◄── causal mask
│  │ + Residual Connection   │ │
│  ├─────────────────────────┤ │
│  │ LayerNorm               │ │
│  │ Feed-Forward (GELU)     │ │
│  │ + Residual Connection   │ │
│  └─────────────────────────┘ │
└──────────────────────────────┘
   │
   ▼
LayerNorm ──► Linear ──► Logits (vocab_size)
```

## Model Configuration

| Hyperparameter | Value | Notes |
|---|---|---|
| `vocab_size` | 256 | ASCII character-level |
| `d_model` | 64 | Embedding dimension |
| `n_heads` | 4 | Attention heads |
| `d_ff` | 256 | Feed-forward inner dim (4× d_model) |
| `n_layers` | 4 | Decoder blocks |
| `max_seq_len` | 128 | Context window |

## Dependencies

- **PyTorch** >= 2.0 — tensor operations and neural network modules
- **NumPy** >= 1.24 — numerical utilities
- **matplotlib** >= 3.7 — all visualisations
- **ipykernel** >= 6.25 — Jupyter kernel support

## Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the original transformer paper
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Jay Alammar's visual guide
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) — Harvard NLP line-by-line
- [nanoGPT](https://github.com/karpathy/nanoGPT) — Andrej Karpathy's minimal GPT

## License

MIT
