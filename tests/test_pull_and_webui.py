"""Offline CPU tests for `solera pull` (download/reuse/storage) and the baseline web UI at `GET /`.

    PF_CPU=1 python -m tests.test_pull_and_webui
Writes nothing outside a temporary directory and makes zero network requests.
"""

import os
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx

if os.environ.get("PF_CPU"):
    mx.set_default_device(mx.cpu)

from solera import pull as pull_mod
from solera import storage
from solera.profile import resolve
from solera.serve import create_app
from solera.webui import BASELINE_HTML
from tests.test_source_store import _checkpoint


def main():
    q = lambda *_: None
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        old_home = os.environ.get("SOLERA_HOME")
        os.environ["SOLERA_HOME"] = str(tmp / "solera-home")
        try:
            # 1. Build a tiny Gemma 4 checkpoint fixture and test `find_existing`.
            lm_parent = tmp / "lmstudio" / "mlx-community--gemma-4-tiny"
            lm_parent.mkdir(parents=True)
            _, ck = _checkpoint("gemma4", lm_parent)
            p = resolve("gemma4-26b")
            assert p.repo == "mlx-community/gemma-4-26b-a4b-it-4bit"
            hits = pull_mod.find_existing(p, search_roots=[tmp / "lmstudio"])
            assert len(hits) == 1 and hits[0].resolve() == ck.resolve(), hits

            # 2. `pull --storage shared` reuses existing checkpoint without calling download_fn.
            dl_calls = []

            def fake_download(repo_id, local_dir, revision=None):
                dl_calls.append((repo_id, str(local_dir), revision))
                shutil.copytree(ck, local_dir, dirs_exist_ok=True)
                return str(local_dir)

            shared_out = pull_mod.pull(
                "gemma4-26b",
                storage_mode="shared",
                search_roots=[tmp / "lmstudio"],
                download_fn=fake_download,
                log=q,
            )
            assert dl_calls == [], f"should reuse existing copy, got {dl_calls}"
            assert storage.kind(shared_out) == "shared"
            assert not (Path(shared_out) / "experts.bin").exists()

            # 3. `pull --storage fast --force-download` downloads, packs, verifies, and cleans temp download.
            dl_dir = tmp / "dl-fast"
            fast_out = pull_mod.pull(
                "gemma4-26b",
                storage_mode="fast",
                download_dir=dl_dir,
                force_download=True,
                download_fn=fake_download,
                log=q,
            )
            assert len(dl_calls) == 1
            assert storage.kind(fast_out) == "fast"
            assert (Path(fast_out) / "experts.bin").is_file()
            assert not dl_dir.exists(), "temporary download should be cleaned up after verified fast pack"

            # 4. `pull --download-only` downloads standard checkpoint without packing.
            dl_only_dir = tmp / "dl-only"
            got = pull_mod.pull(
                "gemma4-26b",
                download_dir=dl_only_dir,
                download_only=True,
                download_fn=fake_download,
                log=q,
            )
            assert Path(got) == dl_only_dir and (dl_only_dir / "config.json").is_file()
            assert storage.kind(dl_only_dir) is None
        finally:
            if old_home is None:
                os.environ.pop("SOLERA_HOME", None)
            else:
                os.environ["SOLERA_HOME"] = old_home

    # 5. Baseline web UI served at GET / is self-contained (zero external CDN URLs).
    assert "http://" not in BASELINE_HTML and "https://" not in BASELINE_HTML
    assert "/v1/chat/completions" in BASELINE_HTML and "/v1/models" in BASELINE_HTML and "/stats" in BASELINE_HTML

    class DummyWorker:
        engine = None
        def status(self):
            return {"busy": False, "queued": 0}

    app = create_app(DummyWorker())
    root_route = [r for r in app.routes if getattr(r, "path", None) == "/"][0]
    html = root_route.endpoint()
    assert html == BASELINE_HTML

    print("test_pull_and_webui: all passed")


if __name__ == "__main__":
    main()
