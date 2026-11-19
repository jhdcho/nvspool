"""Every test module runs as `python -m tests.<name>`, which imports this package first.
PF_CPU=1 keeps the whole run on the CPU (CI has no usable GPU)."""

import os

if os.environ.get("PF_CPU"):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
