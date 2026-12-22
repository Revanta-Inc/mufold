from pathlib import Path

import pytest

from mufold_bench.perf import _accel, large_n

_ENV = dict.fromkeys(("device", "backend", "hpf_backend", "git_sha"), "test")


def _pass_rec(model: str, size: int, steps: int) -> dict[str, object]:
    return {
        "kind": "large_n", "model": model, "size": size, "steps": steps, "status": "pass",
        "peak_mem_mb": None, "atoms": 0, **dict.fromkeys(("wall_s", "trunk_s", "conf_s", "diff_s", "lm_s"), 0.0),
    }


@pytest.mark.parametrize(
    ("crash_at", "launches", "statuses"),
    [
        (None, 1, {1: "pass", 2: "pass", 3: "pass"}),
        (2, 2, {1: "pass", 2: "pass", 3: "pass"}),
        (1, 1, {1: "fail"}),
    ],
)
def test_driver_retries_crashed_size_once_fresh(monkeypatch, tmp_path: Path, crash_at, launches, statuses):
    calls: list[list[int]] = []
    monkeypatch.setattr(_accel, "runtime_info", lambda: _ENV)

    def fake_launch(model, sizes, args):
        calls.append(list(sizes))
        for n in sizes:
            if n == crash_at and len(calls) == 1:
                return "exit 1"
            large_n._save_record(args.out, _pass_rec(model, n, args.steps), _ENV, args)
        return None

    monkeypatch.setattr(large_n, "_launch", fake_launch)
    argv = ["--out", str(tmp_path / "out.parquet"), "--models", "boltz2", "--sizes", "3", "1", "2"]
    other = large_n.build_parser().parse_args([*argv, "--precision", "fp32"])
    large_n._save_record(other.out, _pass_rec("boltz2", 1, other.steps), _ENV, other)
    records = large_n.run_large_n(large_n.build_parser().parse_args(argv))
    assert len(calls) == launches
    assert {r["size"]: r["status"] for r in records} == statuses


def test_driver_steps_down_when_previous_max_fails(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(_accel, "runtime_info", lambda: _ENV)
    monkeypatch.setattr(large_n, "PREVIOUS_MAX", {"boltz2": 3000})

    def fake_launch(model, sizes, args):
        for n in sizes:
            if n > 2000:
                return "exit 1"
            large_n._save_record(args.out, _pass_rec(model, n, args.steps), _ENV, args)
        return None

    monkeypatch.setattr(large_n, "_launch", fake_launch)
    argv = ["--out", str(tmp_path / "out.parquet"), "--models", "boltz2", "--step", "500"]
    records = large_n.run_large_n(large_n.build_parser().parse_args(argv))
    assert {r["size"]: r["status"] for r in records} == {2000: "pass", 2500: "fail", 3000: "fail"}
