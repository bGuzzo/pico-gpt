---
language: en
library_name: pytorch
tags:
  - llama
  - tinyllm
  - chat
  - cpu
  - from-scratch
datasets:
  - wikimedia/wikipedia
  - HuggingFaceTB/everyday-conversations-llama3.1-2k
  - databricks/databricks-dolly-15k
---

# Pico-GPT

A 15.7M-parameter Llama-style chat model, trained from scratch on a CPU only.
Code: [bGuzzo/pico-gpt](https://github.com/bGuzzo/pico-gpt).

This is an educational model. It gives short, simple answers. It is not a
general assistant.

## Model

| Property | Value |
| --- | --- |
| Parameters | 15,735,168 |
| Layers | 8 |
| Dim | 384 |
| Heads | 6 |
| SwiGLU hidden | 1,024 |
| Context | 256 tokens |
| Tokenizer | byte-level BPE, 4,096 tokens, 5 chat special tokens |
| Precision | fp32 |
| Weights | 63 MB |

The decoder uses RMSNorm, RoPE, SwiGLU, no biases, and tied input and output
embeddings.

## Training

| Phase | Data | Tokens | Time |
| --- | --- | --- | --- |
| Pretraining | Simple English Wikipedia, one sentence per sample | 204M | 10.9 h |
| Fine-tuning | 26,745 chats | 11.5M | 34 min |

Pretraining loss: 8.39 to 2.61 (1.17 bits per byte). Fine-tuning loss: 3.14 to
1.42. The model stops after one sentence in 100 of 100 test questions.

Host: CPU only, AWS Graviton, 16 cores, fp32. Mean speed: about 5,200
tokens/s.

## Files

- `base/`: pretrained model, tokenizer, metrics, loss chart
- `sft/`: chat model, tokenizer, metrics, loss chart

Each folder holds `model.safetensors`, `config.json`, `tokenizer.json`,
`metrics.json`, and `loss.png`.

## Use

The weights are on Hugging Face:
[bguzzo2k/pico-gpt](https://huggingface.co/bguzzo2k/pico-gpt).
The architecture is not in `transformers`. Load the weights with the code in
the repo:

```bash
git clone https://github.com/bGuzzo/pico-gpt.git
cd pico-gpt
uv sync
uv run hf download bguzzo2k/pico-gpt --local-dir checkpoints/sft
uv run pico-gpt chat --prompt "What is the Moon?"
```

## Limits

- It knows Simple English Wikipedia up to 2023. It does not know recent events.
- It answers with one short sentence. Long reasoning fails.
- It has no safety training.
- The context is 256 tokens, so long chats lose their start.
