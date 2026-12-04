"""nvspool <command>   (or python -m nvspool <command>)

    models [--models-dir DIR]     list supported model profiles, RAM tiers, strategies, and local copies
    pull [model]                  download (or locate) a 4-bit MLX checkpoint and set up fast or shared storage
    run [model[:strategy]]        CLI: interactive terminal chat (/set strategy, /stats, /clear, /bye)
    app [model[:strategy]]        Baseline web app: starts the local server and opens http://127.0.0.1:11500/
    serve [model[:strategy]]      OpenAI-compatible server on 127.0.0.1 (also serves the baseline web UI at /)
        pull, run, app, serve: --storage fast (default) | shared, --from <checkpoint or copy>,
        --store-dir <dir>, --side   (see src/nvspool/storage.py)
    ps [--port 11500]             what the running server holds, and its last request
    inspect <checkpoint>          fit report from config and headers only
    pack <checkpoint> <out>       build the packed directory, then verify it
    index <checkpoint> <out> [--side]  like pack, but no experts.bin: experts stream from the checkpoint
                                  (the shared copy); --side also packs scales and biases (~6%) into side.bin
    verify <packed>               40 random records against the source
"""

import argparse
import sys


def _models_main(argv):
    from nvspool.profile import list_names, resolve
    from nvspool.storage import discover_stores

    ap = argparse.ArgumentParser(prog="nvspool models",
                                 description="List supported model profiles, RAM tiers, strategies, and ready local stores.")
    ap.add_argument("--models-dir", action="append", default=[], metavar="DIR",
                    help="extra directory to scan for ready fast/shared model stores (repeatable)")
    a = ap.parse_args(argv)
    ready = discover_stores(models_dirs=a.models_dir)
    for name in list_names():
        p = resolve(name)
        tiers = ", ".join(f"{gb} GB" for gb in sorted(p.tiers))
        strats = ", ".join(f"{s}*" if s == p.strategy else s for s in p.strategies)
        size = f"{p.size_gb:.1f} GB" if p.size_gb else "-"
        loc = ready.get(name)
        status = f"ready ({loc['storage']}: {loc['store']})" if loc else "not set up"
        print(f"{name:14s}  {size:8s}  tiers: {tiers:15s}  strategies: {strats}")
        print(f"{'':14s}  repo: {p.repo or '-'}  |  {status}")
    print("\n* default strategy. Pass <profile>:<strategy> to run, app, or serve (e.g. qwen36-35b:exact).")


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        from nvspool.profile import format_models_help
        print(__doc__.rstrip() + "\n\n" + format_models_help())
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "models":
        _models_main(rest)
    elif cmd == "pull":
        from nvspool.pull import main as pull
        pull(rest)
    elif cmd == "inspect":
        from nvspool.inspect import inspect, print_report
        print_report(inspect(rest[0]))
    elif cmd == "pack":
        from nvspool.store import pack, verify
        pack(rest[0], rest[1])
        if not verify(rest[1])["passed"]:
            sys.exit(1)
    elif cmd == "index":
        from nvspool.store import index, verify
        index(rest[0], rest[1], side="--side" in rest[2:])
        if not verify(rest[1])["passed"]:
            sys.exit(1)
    elif cmd == "verify":
        from nvspool.store import verify
        if not verify(rest[0])["passed"]:
            sys.exit(1)
    elif cmd == "run":
        from nvspool.chat import main as run
        run(rest)
    elif cmd == "app":
        from nvspool.serve import app_main
        app_main(rest)
    elif cmd == "serve":
        from nvspool.serve import main as serve
        serve(rest)
    elif cmd == "ps":
        from nvspool.serve import ps_main
        ps_main(rest)
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")


def cli():
    """Console-script entry point (pyproject.toml `nvspool`): same as python -m nvspool."""
    main(sys.argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
