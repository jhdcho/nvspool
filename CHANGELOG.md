# Changelog

## 0.1.0 (unreleased)

- `solera run` (terminal chat) and `solera serve` (OpenAI-compatible server on 127.0.0.1).
- Models: Qwen3.6-35B-A3B, Gemma 4 26B-A4B, GLM-4.7-Flash (MLX 4-bit checkpoints).
- Memory tiers: experts stream from the SSD and only a capped pool stays in RAM.
- Storage: a fast copy (default) or a shared copy that reads the checkpoint you already have.
