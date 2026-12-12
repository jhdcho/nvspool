"""CLI subcommands for lossless 4-bit dense models (``nvspool dense <cmd>``).

    nvspool dense pack <checkpoint> <out> [--mtp <dir>] [--fr-spec-shortlist 32768] [--overwrite]
    nvspool dense verify <store>
    nvspool dense run <store> [--prompt TEXT] [--max-tokens N] [--no-thinking]
    nvspool dense serve <store> [--host 127.0.0.1] [--port 11500] [--context 32768]
    nvspool dense app <store> [--host 127.0.0.1] [--port 11500] [--context 32768]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence


def _cmd_pack(argv: Sequence[str]) -> int:
    from nvspool.dense.pack import pack_dense_checkpoint, verify_dense_store

    ap = argparse.ArgumentParser(prog="nvspool dense pack", description="Pack a 4-bit MLX dense checkpoint.")
    ap.add_argument("checkpoint", help="Source 4-bit MLX checkpoint directory")
    ap.add_argument("out", help="Output packed dense store directory")
    ap.add_argument("--mtp", default=None, help="Optional MTP head checkpoint directory or .safetensors file")
    ap.add_argument("--fr-spec-shortlist", type=int, default=32768, help="BPE FR-Spec shortlist size (0 to disable)")
    ap.add_argument("--embed-cache-mb", type=int, default=16, help="EmbedStore LRU cache size in MiB")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite an existing packed store")
    args = ap.parse_args(argv)

    pack_dense_checkpoint(
        args.checkpoint,
        args.out,
        mtp_checkpoint=args.mtp,
        fr_spec_shortlist=args.fr_spec_shortlist,
        embed_cache_mb=args.embed_cache_mb,
        overwrite=args.overwrite,
    )
    ver = verify_dense_store(args.out)
    print(json.dumps(ver, indent=2))
    return 0 if ver["passed"] else 1


def _cmd_verify(argv: Sequence[str]) -> int:
    from nvspool.dense.pack import verify_dense_store

    ap = argparse.ArgumentParser(prog="nvspool dense verify", description="Verify a packed dense store.")
    ap.add_argument("store", help="Packed dense store directory")
    args = ap.parse_args(argv)

    ver = verify_dense_store(args.store)
    print(json.dumps(ver, indent=2))
    return 0 if ver["passed"] else 1


def _cmd_run(argv: Sequence[str]) -> int:
    from nvspool.dense.defaults import create_dense_runtime

    ap = argparse.ArgumentParser(prog="nvspool dense run", description="Run single-shot or interactive dense chat.")
    ap.add_argument("store", help="Packed dense store directory")
    ap.add_argument("--prompt", default=None, help="Single-shot prompt text (interactive REPL if omitted)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Maximum generated tokens per turn")
    ap.add_argument("--fr-spec", default=None, help="Optional path to FR-Spec .npz file")
    ap.add_argument("--blocked-qsdpa-mb", type=float, default=384.0, help="Blocked Q-SDPA score budget (MiB)")
    ap.add_argument("--no-thinking", action="store_true", help="Disable chat-template thinking mode")
    args = ap.parse_args(argv)

    rt = create_dense_runtime(
        args.store,
        blocked_qsdpa_mb=args.blocked_qsdpa_mb,
        fr_spec_path=args.fr_spec,
    )
    try:
        tok = rt.tokenizer

        def _encode_prompt(text: str) -> list[int]:
            if tok is None:
                raise RuntimeError("Packed store does not contain tokenizer files")
            if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
                try:
                    rendered = tok.apply_chat_template(
                        [{"role": "user", "content": text}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=not args.no_thinking,
                    )
                except TypeError:
                    rendered = tok.apply_chat_template(
                        [{"role": "user", "content": text}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                return [int(t) for t in tok.encode(rendered)]
            return [int(t) for t in tok.encode(text)]

        if args.prompt is not None:
            res = rt.generate(_encode_prompt(args.prompt), max_new=args.max_tokens)
            print(res["text"])
            print(
                f"\n[prefill {res['prefill_tok_s']:.1f} tok/s | decode {res['decode_tok_s']:.1f} tok/s | "
                f"AL {res['mtp_stats'].get('mean_al', 1.0):.2f}]",
                file=sys.stderr,
            )
            return 0

        print("nvspool dense interactive chat (/stats, /sleep, /wake, /bye)")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/bye", "/quit", "/exit"):
                break
            if line == "/stats":
                print(json.dumps(rt.get_io_stats(), indent=2))
                continue
            if line == "/sleep":
                print(json.dumps(rt.sleep_weights(), indent=2))
                continue
            if line == "/wake":
                print(json.dumps(rt.wake_weights(), indent=2))
                continue
            res = rt.generate(_encode_prompt(line), max_new=args.max_tokens)
            print(res["text"])
            print(
                f"[prefill {res['prefill_tok_s']:.1f} tok/s | decode {res['decode_tok_s']:.1f} tok/s]",
                file=sys.stderr,
            )
        return 0
    finally:
        rt.close()


def _cmd_serve(argv: Sequence[str], *, open_browser: bool = False) -> int:
    from nvspool.dense.serve_adapter import serve_dense

    prog = "nvspool dense app" if open_browser else "nvspool dense serve"
    ap = argparse.ArgumentParser(prog=prog, description="Serve a packed dense store via OpenAI API & Web UI.")
    ap.add_argument("store", help="Packed dense store directory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11500)
    ap.add_argument("--fr-spec", default=None, help="Optional path to FR-Spec .npz file")
    ap.add_argument("--blocked-qsdpa-mb", type=float, default=384.0)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--prefix-cache-dir", default=None)
    ap.add_argument("--name", default=None, help="Model display name exposed in /v1/models")
    args = ap.parse_args(argv)

    return serve_dense(
        args.store,
        host=args.host,
        port=args.port,
        fr_spec_path=args.fr_spec,
        blocked_qsdpa_mb=args.blocked_qsdpa_mb,
        context=args.context,
        prefix_cache_dir=args.prefix_cache_dir,
        model_name=args.name,
        open_browser=open_browser,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__.rstrip())
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "pack":
        return _cmd_pack(rest)
    if cmd == "verify":
        return _cmd_verify(rest)
    if cmd == "run":
        return _cmd_run(rest)
    if cmd == "serve":
        return _cmd_serve(rest, open_browser=False)
    if cmd == "app":
        return _cmd_serve(rest, open_browser=True)
    raise SystemExit(f"unknown dense command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    raise SystemExit(main())
