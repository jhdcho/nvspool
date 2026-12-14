"""Allow ``python -m nvspool.dense <subcommand>`` invocation."""

from nvspool.dense.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
