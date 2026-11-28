# GPT from scratch

A character-level, decoder-only Transformer (GPT-style) language model written from scratch in PyTorch. No high-level model libraries: attention, transformer blocks, the training loop and sampling are all implemented by hand in a single script.

## What's inside
- **Self-attention heads** with causal masking, combined into **multi-head attention**
- **Transformer blocks**: attention + feed-forward, residual connections, LayerNorm and dropout
- **Token + positional embeddings** and a language-model head over the character vocabulary
- **Training loop** with train/validation loss estimation, then **autoregressive text generation**
- Runs on **CUDA**, **Apple MPS** or CPU; model graph and summary via `torchview` / `torchinfo`

## Default hyperparameters
| Setting | Value |
|---|---|
| Context length (block size) | 256 |
| Embedding size | 384 |
| Attention heads | 6 |
| Transformer layers | 6 |
| Dropout | 0.2 |
| Batch size | 64 |
| Learning rate | 3e-4 |
| Training iterations | 5,000 |

## Run it
```bash
pip install -r requirements.txt
python bigram-v2.py
```
