"""nvspool.storage.ensure: the --storage / --from choices of `run` and `serve`, on a tiny Gemma checkpoint.

    python -m tests.test_storage        # PF_CPU=1 to keep it off the GPU
Writes nothing outside a temporary directory.
"""

import os
import tempfile
from pathlib import Path

import mlx.core as mx

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from nvspool import storage
from nvspool.profile import Profile
from tests.test_source_store import _checkpoint


def _fails(f, want):
    try:
        f()
    except SystemExit as e:
        assert want in str(e), (want, str(e))
        return
    raise AssertionError(f"expected an error containing {want!r}")


def main():
    q = lambda *_: None
    with tempfile.TemporaryDirectory() as d:
        _, ck = _checkpoint("gemma4", d)
        p = Profile(name="t", packed=str(Path(d) / "store"))
        # nothing made yet, no --from
        _fails(lambda: storage.ensure(p, "fast", log=q), "no fast copy")
        _fails(lambda: storage.ensure(p, "shared", log=q), "no shared copy")
        _fails(lambda: storage.ensure(p, "turbo", log=q), "use fast or shared")
        _fails(lambda: storage.ensure(p, "fast", src=Path(d), log=q), "not a model checkpoint")
        # case: existing standard files, shared
        sh = storage.ensure(p, "shared", src=ck, log=q)
        assert sh == p.packed + "-shared" and storage.kind(sh) == "shared"
        assert not (Path(sh) / "experts.bin").exists()
        t = (Path(sh) / "manifest.json").stat().st_mtime_ns
        assert storage.ensure(p, "shared", src=ck, log=q) == sh                 # reused, not rebuilt
        assert (Path(sh) / "manifest.json").stat().st_mtime_ns == t
        assert storage.ensure(p, "shared", log=q) == sh                          # later: no --from needed
        # case: fast copy from the same files
        fa = storage.ensure(p, "fast", src=ck, log=q)
        assert fa == p.packed and storage.kind(fa) == "fast"
        assert storage.ensure(p, "fast", log=q) == fa
        # --from a copy NVSpool made: used as it is, whatever --storage says
        assert storage.ensure(p, "fast", src=sh, log=q) == str(sh)
        assert storage.ensure(p, "shared", src=fa, log=q) == str(fa)
        # never overwrite: a directory holding something else
        other = Path(d) / "other"
        other.mkdir()
        (other / "keep.txt").write_text("mine")
        _fails(lambda: storage.ensure(p, "fast", src=ck, out=str(other), log=q), "not overwritten")
        assert (other / "keep.txt").read_text() == "mine"
        # a shared copy whose original changed
        f = sorted(ck.glob("*.safetensors"))[0]
        st = f.stat()
        os.utime(f, (st.st_atime, st.st_mtime + 10))
        _fails(lambda: storage.ensure(p, "shared", src=ck, log=q), "no longer matches")
    print("test_storage: all passed")


if __name__ == "__main__":
    main()
