"""nvspool <command>   (or python -m nvspool <command>)

    models [--all] [--models-dir DIR]
                                  list supported models, RAM tiers, modes (:turbo / --all), and local copies
    pull [model] [--with-mtp]     download (or locate) a 4-bit MLX checkpoint and set up fast or shared storage
    run [model[:strategy]]        CLI: interactive terminal chat (/set strategy, /stats, /clear, /bye)
    app [model[:strategy]]        Web app: starts the local server and opens http://127.0.0.1:11500/
                                  (routes qwen4-35b:turbo -> qwen4-fast, qwen38-27b -> dense automatically)
    serve [model[:strategy]]      OpenAI-compatible server on 127.0.0.1 (also serves the web UI at /)
        pull, run, app, serve: --storage fast (default) | shared, --from <checkpoint or copy>,
        --store-dir <dir>, --side   (see src/nvspool/storage.py)
    ps [--port 11500]             what the running server holds, and its last request
    inspect <checkpoint>          fit report from config and headers only
    pack <checkpoint> <out>       build the packed directory, then verify it
    index <checkpoint> <out> [--side]  like pack, but no experts.bin: experts stream from the checkpoint
                                  (the shared copy); --side also packs scales and biases (~6%) into side.bin
    verify <packed>               40 random records against the source
    dense <subcommand>            lossless 4-bit dense runtime (pack, verify, run, serve, app)
    qwen4-fast [fetch-mtp|flags]  accelerated Qwen4-35B-A3B server (turbo, top4fast, exactfast, top4)
"""

import argparse
from pathlib import Path
import sys

_QWEN4_FAST_TAGS = frozenset({"turbo", "top4fast", "exactfast", "exactfast-mtp"})
_VALUE_FLAGS = frozenset({
    "--host",
    "--port",
    "--store-dir",
    "--context",
    "--mtp-weights",
    "--prefix-cache-dir",
    "--prefix-max-cache-gb",
    "--cache-limit-mb",
    "--threads",
    "--thinking-temp",
    "--thinking-top-p",
    "--thinking-rep-penalty",
    "--ram-gb",
    "--cap",
    "--path",
    "--storage",
    "--from",
    "--models-dir",
    "--max-batch",
    "--kv-budget-mb",
    "--max-pad-waste-mb",
    "--fr-spec",
    "--blocked-qsdpa-mb",
    "--name",
    "--max-tokens",
    "--prompt",
    "--temp",
})


def _extract_model_arg(argv):
    """Return ``(model_arg, remaining_argv)`` extracting the first positional argument."""
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if tok.startswith("-"):
            if "=" not in tok and tok in _VALUE_FLAGS:
                i += 2
            else:
                i += 1
            continue
        return tok, list(argv[:i]) + list(argv[i + 1 :])
    return None, list(argv)


def _route_app_or_serve(cmd, rest):
    """Route ``qwen4-35b:turbo`` (and fast aliases) -> ``qwen4_fast`` and ``qwen38-27b`` -> ``dense``."""
    model_arg, flags = _extract_model_arg(rest)
    if not model_arg:
        return None

    wants_help = any(t in ("-h", "--help") for t in flags)
    base, sep, tag = model_arg.partition(":")

    if base == "qwen4-35b" and sep and tag in _QWEN4_FAST_TAGS:
        if wants_help:
            return ("qwen4-fast", ["--help"])

        q4_args = ["--preset", tag]
        keep_value = {
            "--host",
            "--port",
            "--context",
            "--mtp-weights",
            "--prefix-cache-dir",
            "--prefix-max-cache-gb",
            "--cache-limit-mb",
            "--threads",
            "--thinking-temp",
            "--thinking-top-p",
            "--thinking-rep-penalty",
        }
        keep_bool = {"--no-prefix-cache", "--dry-run", "--skip-self-check", "--open-browser"}
        is_dry_run = False
        explicit_store_dir = None
        storage_mode = "fast"
        from_path = None
        models_dirs = []
        side_flag = False
        i = 0
        while i < len(flags):
            tok = flags[i]
            flag_name, has_eq, eq_val = tok.partition("=")
            if flag_name == "--store-dir":
                if has_eq:
                    explicit_store_dir = eq_val
                    i += 1
                elif i + 1 < len(flags):
                    explicit_store_dir = flags[i + 1]
                    i += 2
                else:
                    i += 1
            elif flag_name == "--storage":
                if has_eq:
                    storage_mode = eq_val
                    i += 1
                elif i + 1 < len(flags):
                    storage_mode = flags[i + 1]
                    i += 2
                else:
                    i += 1
            elif flag_name == "--from":
                if has_eq:
                    from_path = eq_val
                    i += 1
                elif i + 1 < len(flags):
                    from_path = flags[i + 1]
                    i += 2
                else:
                    i += 1
            elif flag_name == "--models-dir":
                if has_eq:
                    models_dirs.append(eq_val)
                    i += 1
                elif i + 1 < len(flags):
                    models_dirs.append(flags[i + 1])
                    i += 2
                else:
                    i += 1
            elif flag_name == "--side":
                side_flag = True
                i += 1
            elif flag_name in keep_value:
                if has_eq:
                    q4_args.append(tok)
                    i += 1
                elif i + 1 < len(flags):
                    q4_args.extend([tok, flags[i + 1]])
                    i += 2
                else:
                    i += 1
            elif flag_name in keep_bool:
                if flag_name == "--dry-run":
                    is_dry_run = True
                q4_args.append(tok)
                i += 1
            else:
                raise SystemExit(
                    f"{model_arg}: unsupported option {flag_name!r} "
                    f"(presets use a fixed RAM/cap configuration; run 'nvspool {cmd} {model_arg} --help' for supported flags)"
                )

        resolved_store = explicit_store_dir
        if from_path is not None:
            if is_dry_run:
                resolved_store = explicit_store_dir or from_path
            else:
                from nvspool.profile import resolve as resolve_profile
                from nvspool.storage import ensure as ensure_store

                resolved_store = ensure_store(
                    resolve_profile("qwen4-35b"),
                    storage=storage_mode,
                    src=from_path,
                    out=explicit_store_dir,
                    side=side_flag,
                )
        elif resolved_store is None and (storage_mode != "fast" or models_dirs):
            from nvspool.profile import resolve as resolve_profile
            from nvspool.storage import default_dir, discover_stores

            found = discover_stores(models_dirs=models_dirs, storage=storage_mode)
            entry = found.get("qwen4-35b")
            if entry is not None and (storage_mode == "fast" or entry.get("storage") == storage_mode):
                resolved_store = entry["store"]
            else:
                resolved_store = default_dir(resolve_profile("qwen4-35b"), storage_mode)

        if resolved_store is not None:
            q4_args.extend(["--store-dir", str(resolved_store)])
        if cmd == "app" and not is_dry_run and "--open-browser" not in q4_args:
            q4_args.append("--open-browser")
        return ("qwen4-fast", q4_args)

    if base == "qwen38-27b":
        if wants_help:
            return ("dense", [cmd, "--help"])

        from nvspool.profile import home

        store_dir = None
        models_dirs = []
        dense_flags = []
        keep_value = {
            "--host",
            "--port",
            "--context",
            "--fr-spec",
            "--blocked-qsdpa-mb",
            "--prefix-cache-dir",
            "--name",
        }
        i = 0
        while i < len(flags):
            tok = flags[i]
            flag_name, has_eq, eq_val = tok.partition("=")
            if flag_name in ("--store-dir", "--from"):
                if has_eq:
                    store_dir = eq_val
                    i += 1
                elif i + 1 < len(flags):
                    store_dir = flags[i + 1]
                    i += 2
                else:
                    i += 1
            elif flag_name == "--models-dir":
                if has_eq:
                    models_dirs.append(eq_val)
                    i += 1
                elif i + 1 < len(flags):
                    models_dirs.append(flags[i + 1])
                    i += 2
                else:
                    i += 1
            elif flag_name in keep_value:
                if has_eq:
                    dense_flags.append(tok)
                    i += 1
                elif i + 1 < len(flags):
                    dense_flags.extend([tok, flags[i + 1]])
                    i += 2
                else:
                    i += 1
            else:
                raise SystemExit(
                    f"{model_arg}: unsupported option {flag_name!r} "
                    f"(dense runtime uses a single lossless 16-18 GB configuration; "
                    f"run 'nvspool {cmd} qwen38-27b --help' for supported flags)"
                )
        if not store_dir:
            for root in models_dirs:
                cand = Path(root).expanduser() / "qwen38-27b"
                if (cand / "manifest.json").is_file():
                    store_dir = str(cand)
                    break
        if not store_dir:
            store_dir = str(home() / "models" / "qwen38-27b")
        return ("dense", [cmd, store_dir, *dense_flags])

    return None


def _models_main(argv):
    from nvspool.profile import home, list_names, resolve
    from nvspool.storage import discover_stores

    ap = argparse.ArgumentParser(
        prog="nvspool models",
        description="List supported models, RAM tiers, modes, and ready local stores.",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        dest="show_all",
        help="show all advanced and legacy strategy tags",
    )
    ap.add_argument(
        "--models-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="extra directory to scan for ready fast/shared model stores (repeatable)",
    )
    a = ap.parse_args(argv)
    ready = discover_stores(models_dirs=a.models_dir)
    for name in list_names():
        p = resolve(name)
        tiers = ", ".join(f"{gb} GB" for gb in sorted(p.tiers))
        size = f"{p.size_gb:.1f} GB" if p.size_gb else "-"
        loc = ready.get(name)
        status = f"ready ({loc['storage']}: {loc['store']})" if loc else "not set up"
        if a.show_all:
            strats = ", ".join(f"{s}*" if s == p.strategy else s for s in p.strategies)
            if p.accelerated_strategies:
                accel = ", ".join(p.accelerated_strategies)
                print(f"{name:14s}  {size:8s}  tiers: {tiers:15s}  strategies: {strats}  |  accelerated: {accel}")
            else:
                print(f"{name:14s}  {size:8s}  tiers: {tiers:15s}  strategies: {strats}")
        else:
            modes = [f"{name} (<10 GB default)"]
            if "turbo" in p.accelerated_strategies:
                if name == "qwen4-35b":
                    modes.append(f"{name}:turbo (~20 GB, MTP)")
                else:
                    est = f"~{round(p.size_gb)} GB, " if p.size_gb else ""
                    modes.append(f"{name}:turbo ({est}all-resident)")
            print(f"{name:14s}  {size:8s}  tiers: {tiers:15s}  modes: {', '.join(modes)}")
        print(f"{'':14s}  repo: {p.repo or '-'}  |  {status}")

    dense_candidates = []
    for raw in a.models_dir:
        if raw:
            root = Path(raw).expanduser()
            dense_candidates.append(root / "qwen38-27b")
            if root.name == "qwen38-27b":
                dense_candidates.append(root)
    dense_candidates.append(home() / "models" / "qwen38-27b")
    dense_dir = next(
        (
            cand
            for cand in dense_candidates
            if (cand / "manifest.json").is_file()
            and (cand / "core.safetensors").is_file()
            and (cand / "embed.bin").is_file()
        ),
        None,
    )
    dense_status = f"ready (dense: {dense_dir})" if dense_dir is not None else "not set up"
    print(f"{'qwen38-27b':14s}  {'15.7 GB':8s}  tiers: {'16-18 GB (128k)':15s}  modes: qwen38-27b (lossless dense)")
    print(f"{'':14s}  command: nvspool dense  |  {dense_status}")

    if a.show_all:
        print("\n* default strategy. Pass <profile>:<strategy> to run, app, or serve (e.g. qwen4-35b:turbo).")
    else:
        print("\nBare name = everyday <10 GB default; add :turbo where available for ~20 GB high-speed mode.")
        print("Run `nvspool models --all` to list all advanced and legacy strategy tags.")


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
        model_arg, run_flags = _extract_model_arg(rest)
        if model_arg:
            base, sep, tag = model_arg.partition(":")
            if base == "qwen4-35b" and sep and tag in _QWEN4_FAST_TAGS:
                raise SystemExit(
                    f"qwen4-35b:{tag} runs on the accelerated qwen4-fast server; "
                    f"use 'nvspool app qwen4-35b:{tag}' or 'nvspool serve qwen4-35b:{tag}'."
                )
            if sep and tag == "turbo" and base != "qwen38-27b":
                raise SystemExit(
                    f"{base}:turbo runs on the unified turbo server; "
                    f"use 'nvspool app {base}:turbo' or 'nvspool serve {base}:turbo'."
                )
            if base == "qwen38-27b":
                if any(t in ("-h", "--help") for t in run_flags):
                    from nvspool.dense.cli import main as dense
                    raise SystemExit(dense(["run", "--help"]))
                from nvspool.dense.cli import main as dense
                from nvspool.profile import home

                store_dir = None
                models_dirs = []
                dense_run_flags = []
                i = 0
                while i < len(run_flags):
                    tok = run_flags[i]
                    flag_name, has_eq, eq_val = tok.partition("=")
                    if flag_name in ("--store-dir", "--from"):
                        if has_eq:
                            store_dir = eq_val
                            i += 1
                        elif i + 1 < len(run_flags):
                            store_dir = run_flags[i + 1]
                            i += 2
                        else:
                            raise SystemExit(f"qwen38-27b: {flag_name} requires a path argument")
                    elif flag_name == "--models-dir":
                        if has_eq:
                            models_dirs.append(eq_val)
                            i += 1
                        elif i + 1 < len(run_flags):
                            models_dirs.append(run_flags[i + 1])
                            i += 2
                        else:
                            raise SystemExit("qwen38-27b: --models-dir requires a directory argument")
                    else:
                        dense_run_flags.append(tok)
                        i += 1
                if not store_dir:
                    for root in models_dirs:
                        cand = Path(root).expanduser() / "qwen38-27b"
                        if (cand / "manifest.json").is_file():
                            store_dir = str(cand)
                            break
                if not store_dir:
                    store_dir = str(home() / "models" / "qwen38-27b")
                raise SystemExit(dense(["run", store_dir, *dense_run_flags]))
        from nvspool.chat import main as run
        run(rest)
    elif cmd in ("app", "serve"):
        from nvspool.unified_serve import main as unified_serve
        raise SystemExit(unified_serve(rest, open_browser=(cmd == "app")))
    elif cmd == "ps":
        from nvspool.serve import ps_main
        ps_main(rest)
    elif cmd == "dense":
        from nvspool.dense.cli import main as dense
        raise SystemExit(dense(rest))
    elif cmd == "qwen4-fast":
        from nvspool.qwen4_fast.cli import main as qwen4_fast
        raise SystemExit(qwen4_fast(rest))
    else:
        raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")


def cli():
    """Console-script entry point (pyproject.toml `nvspool`): same as python -m nvspool."""
    main(sys.argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
