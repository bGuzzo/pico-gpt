# Pico-GPT

```
██████╗ ██╗ ██████╗ ██████╗        ██████╗ ██████╗ ████████╗
██╔══██╗██║██╔════╝██╔═══██╗      ██╔════╝ ██╔══██╗╚══██╔══╝
██████╔╝██║██║     ██║   ██║█████╗██║  ███╗██████╔╝   ██║
██╔═══╝ ██║██║     ██║   ██║╚════╝██║   ██║██╔═══╝    ██║
██║     ██║╚██████╗╚██████╔╝      ╚██████╔╝██║        ██║
╚═╝     ╚═╝ ╚═════╝ ╚═════╝        ╚═════╝ ╚═╝        ╚═╝
```

A 15.7M-parameter chat language model, trained from scratch on a CPU only.

[![Python](https://img.shields.io/badge/Python-3776AB.svg?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![uv](https://img.shields.io/badge/uv-DE5FE9.svg?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/bguzzo2k/pico-gpt)
[![AWS Graviton](https://img.shields.io/badge/AWS%20Graviton-FF9900.svg?logo=amazonwebservices&logoColor=white)](https://aws.amazon.com/ec2/graviton/)

---

## Overview

Pico-GPT builds a small chat model with no GPU: no CUDA, no accelerator, no
external model. It downloads Simple English Wikipedia, trains a tokenizer,
pretrains a decoder, fine-tunes it on chats, and serves a terminal chat.

The full run (pretraining and fine-tuning) takes about 11.5 h of training on a
CPU-only AWS Graviton host. The model runs on any machine with Python 3.12. I
use this project at an internal AWS event to explain LLMs.

### Pico-GPT Model

The decoder follows the Llama shape: RMSNorm, RoPE, SwiGLU, no biases, and
tied input and output embeddings. It has 15,735,168 parameters
(8 layers, dim 384, 6 heads, context 256).

The tokenizer is a byte-level BPE with 4,096 tokens and 5 chat special tokens.

Data is Simple English Wikipedia, split into sentences. The tokenizer puts
`<|bos|>` before each sentence, so the model learns to stop after one
sentence.

Fine-tuning uses 26,745 chats from three sources: 20,000 "What is X?"
questions built from Wikipedia, 2,260 everyday conversations, and 4,485
short Dolly replies. The loss counts only the assistant reply tokens.

### Pretrained Weights

The chat model is on Hugging Face:
[bguzzo2k/pico-gpt](https://huggingface.co/bguzzo2k/pico-gpt).
That repo holds `model.safetensors`, `config.json`, and `tokenizer.json`.
These files are all that `chat` needs.

```bash
# Put the weights in the default chat folder
uv run hf download bguzzo2k/pico-gpt --local-dir checkpoints/sft

# Ask one question
uv run pico-gpt chat --prompt "What is the Moon?"
```

### Entrypoints

The repo has one command, `pico-gpt`, with six subcommands:

- `prepare` downloads Simple English Wikipedia to `data/`.
- `tokenize` trains the BPE tokenizer and writes the token files.
- `pretrain` trains the base model to `checkpoints/base`.
- `sft` fine-tunes the base model to `checkpoints/sft`.
- `chat` runs the terminal chat.
- `plot` draws a loss chart from a `metrics.json`.

---

## Loss Charts

Pretraining: cross-entropy on Simple English Wikipedia sentences.

![Pretraining loss](images/base_loss.png)

*4 epochs, 12,454 steps, 204M tokens, 10.9 h of training. Validation loss
8.39 to 2.61, or 1.17 bits per byte. Mean speed: 5,176 tokens/s.*

Fine-tuning: cross-entropy on the assistant reply tokens.

![Fine-tuning loss](images/sft_loss.png)

*2 epochs, 1,670 steps, 11.5M tokens, 34 min. Loss 3.14 to 1.42. The model
stops after one sentence in 100 of 100 test questions.*

---

## Repo Structure

```
pico-gpt/
├── pyproject.toml           Package manifest: dependencies, pico-gpt script
├── config/
│   ├── model_config.yaml    Tokenizer, model shape, pretraining, fine-tuning
│   └── chat_config.yaml     Default sampling settings of the chat
├── src/pico_gpt/
│   ├── configs/             YAML loading and validated config dataclasses
│   ├── controllers/         Click commands
│   ├── exceptions/          Library exceptions
│   ├── models/              Decoder, tokenizer, chat template, sampling
│   ├── providers/           Data sources, token files, checkpoints, plots
│   ├── services/            Training, tokenizing, fine-tuning, chat
│   └── utils/               Paths and the typed record builder
├── checkpoints/
│   ├── base/                Pretrained model, metrics, loss chart
│   └── sft/                 Chat model, metrics, loss chart
└── data/                    Downloaded data and tokens (not in git)
```

---

## How To Use It

```bash
# Clone the repo
git clone https://github.com/bGuzzo/pico-gpt.git
cd pico-gpt

# Install the environment. On Linux, uv installs the CPU-only torch wheel.
uv sync

# Download the chat model from Hugging Face (63 MB). Skip this to train only.
uv run hf download bguzzo2k/pico-gpt --local-dir checkpoints/sft

# Download Simple English Wikipedia and split it into sentences (about 2 min)
uv run pico-gpt prepare

# Train the tokenizer and write train.bin and val.bin (about 1 min)
uv run pico-gpt tokenize

# Pretrain the base model. 4 epochs take about 11 h on a 16-core Graviton.
uv run pico-gpt pretrain

# Fine-tune the chat model (about 35 min)
uv run pico-gpt sft

# Chat with the trained checkpoint. No training is necessary.
uv run pico-gpt chat

# One answer, greedy decoding
uv run pico-gpt chat --temperature 0 --prompt "What is the Moon?"

# Draw the loss charts again
uv run pico-gpt plot checkpoints/base/metrics.json checkpoints/sft/metrics.json
```

`tokenize`, `pretrain`, and `sft` read `config/model_config.yaml`.
To change the model or the training, edit that file or pass a copy with
`--config`. The loader refuses missing, unknown, and duplicate keys. `sft` and
`chat` take the model shape from the checkpoint.

`pretrain` saves `checkpoints/base/resume.pt` every 500 steps. After an
interruption, run the same command with `--resume`. A resume with changed
training settings is refused.

Each phase writes two files next to its checkpoint:

- `metrics.json`: the setup, every step, every validation check, the sample
  text, and a summary.
- `loss.png`: a seaborn chart of the loss.

`chat` reads its sampling settings from `config/chat_config.yaml`, and each
flag overrides one value: `--temperature`, `--top-k`, `--top-p`,
`--max-new-tokens`, `--seed`. Inside the chat, `/reset` clears the history and
`/quit` exits. Every command has `--help`.

`--max-context-length` sets the tokens kept in the chat context, 256 by
default. The value is capped at the model context of 256. When a new token
arrives at the limit, the oldest token is dropped, so a chat never stops on
length.

Training always runs in fp32.

---

## Tech Stack Used

- Python 3.12 and uv
- PyTorch 2.6, CPU only
- Hugging Face `datasets` (pinned revisions), `tokenizers`, `safetensors`
- NLTK Punkt sentence splitter
- Click, PyYAML
- seaborn, matplotlib, pandas for the loss charts

Data sources:
[wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)
(`20231101.simple`),
[everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k),
[databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
