"""Exercise the installed pipeline using authored inputs and no benchmark data."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def retrieval(worker_image: str | None, real_encoder: bool) -> None:
    import numpy as np
    import torch

    import evaluate
    from src.data import Apps
    from src.evaluation_output import evaluation_run, publish_run
    from src.evaluation_runner import OfflineVerifier

    if torch.version.cuda is not None:
        raise RuntimeError("The environment must use the CPU Torch wheel")
    worker = OfflineVerifier(worker_image) if worker_image else None
    apps = Apps(["a", "b"], ["print(3)", "print(int(input()) * 2)"], ["q"],
                ["Double an integer.\n-----Example-----\nInput\n3\nOutput\n6"], {"q": {"b": 1}})
    if real_encoder:
        # Model provisioning is separate and the caller uses offline mode.
        factory = evaluate.evaluation_encoder
    else:
        from types import SimpleNamespace
        factory = lambda *a, **kw: SimpleNamespace(
            encode_docs=lambda _: (np.array([[1.0], [.5]]), 2),
            encode_queries=lambda _: (np.ones((1, 1)), 1),
            save=lambda: None,
        )
    with TemporaryDirectory(prefix="ctrlfind-smoke-") as parent:
        path = Path(parent).resolve() / "evaluation"
        with patch.object(evaluate, "evaluation_encoder", factory):
            with evaluation_run(path) as run:
                policy = "k50" if worker else "similarity"
                first = evaluate.live_report(apps, "synthetic", policy, 1, worker, workspace=run)
                second = evaluate.live_report(apps, "synthetic", policy, 1, worker, workspace=run)
                publish_run(run, second)
        attempts = [(report["status"], report["queries"]["q"]["verification"])
                    for report in (first, second)]
        assert first["status"] == second["status"] == "complete", attempts
        assert first["metrics"] == second["metrics"], attempts
        assert first["queries"]["q"]["top"] == second["queries"]["q"]["top"], attempts
        if worker:
            assert first["verification"]["attempted"] == second["verification"]["reused"] == 2, attempts
            assert second["queries"]["q"]["top"][0] == "b", attempts
        if real_encoder:
            assert first["encoded"]["documents"] == 2 and second["encoded"]["documents"] == 0
        print("Synthetic evaluation and compatible cache replay passed")


def worker_limits(image: str) -> None:
    from src.evaluation_runner import OfflineVerifier, candidate_limits

    limits = candidate_limits(2)
    probe = """import os
from pathlib import Path
assert os.getuid() == os.getgid() == 65534
assert 'CTRL_FIND_PRIVATE_SENTINEL' not in os.environ
assert set(os.listdir('/sys/class/net')) == {{'lo'}}
assert not Path('/var/run/docker.sock').exists()
assert not Path('/app/artifacts').exists()
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert os.statvfs('/tmp').f_blocks * os.statvfs('/tmp').f_frsize <= {tmpfs_mib} * 1024**2
assert Path('/sys/fs/cgroup/memory.max').read_text().strip() == str({memory_mib} * 1024**2)
assert Path('/sys/fs/cgroup/memory.swap.max').read_text().strip() == '0'
assert Path('/sys/fs/cgroup/pids.max').read_text().strip() == '{pids}'
quota, period = map(int, Path('/sys/fs/cgroup/cpu.max').read_text().split())
assert (quota, period) == ({cpu_quota_us}, {cpu_period_us})
status = Path('/proc/self/status').read_text()
assert 'NoNewPrivs:\\t1' in status and 'CapEff:\\t0000000000000000' in status
print(input())
""".format(**limits)
    codes = [probe, "while True: pass", "import sys; sys.stderr.buffer.write(b'x' * 65537)"]
    worker = OfflineVerifier(image)
    with patch.dict(os.environ, {"CTRL_FIND_PRIVATE_SENTINEL": "local controller only"}):
        outcomes = worker(codes, ("ok", "ok"), 1, workers=2,
                          allow_trailing_padding=False, detailed=True)
    assert [row.value for row in outcomes] == ["PASS", "TIMEOUT", "OUTPUT_LIMIT"], outcomes

    marker = "/tmp/ctrlfind-smoke-" + uuid4().hex
    writer = f"from pathlib import Path\nPath({marker!r}).touch()\nprint('ok')"
    observer = f"from pathlib import Path\nprint('shared' if Path({marker!r}).exists() else 'ok')"
    for workers, pair in ((1, [writer, observer]), (2, [writer, observer]), (2, [observer, writer])):
        assert worker(pair, ("ok", "ok"), 1, workers=workers, allow_trailing_padding=False,
                      detailed=False) == [True, True]
    print("Offline worker restrictions, timeout, output limits and peer temporary-file isolation passed")


def demo_startup() -> None:
    from types import SimpleNamespace
    import numpy as np

    from src.data import Corpus

    encoder = SimpleNamespace(device="cpu", encode_docs=lambda _: (np.ones((1, 1)), 0),
                              encode_query=lambda _: np.ones(1))
    with (patch("src.encoder.E5", return_value=encoder),
          patch("src.data.load_corpus", return_value=Corpus(["d"], ["print(1)"]))):
        import demo
    assert demo._WORKER is None
    assert "similarity" in demo.search("Print one", "Original", 50, False)[1]
    app, theme = demo.build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False,
               prevent_thread_lock=True, theme=theme, css=demo.CSS)
    try:
        with urlopen("http://127.0.0.1:7860/", timeout=10) as response:
            assert response.status == 200
    finally:
        app.close()
    print("Synthetic local demo served HTTP 200")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-image")
    parser.add_argument("--real-encoder", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        demo_startup()
    else:
        if args.worker_image:
            worker_limits(args.worker_image)
        retrieval(args.worker_image, args.real_encoder)
