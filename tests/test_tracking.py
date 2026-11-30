"""tracking.mlflow_run: MLFLOW_TRACKING_URI가 없으면 아무것도 하지 않고, 있으면 run 하나에 기록한다.

mlflow 대신 호출을 적어 두는 가짜 모듈로 돌린다.  mlflow-skinny가 깔려 있으면 마지막 테스트가 진짜 mlflow로
로컬 file store에 기록하고 다시 읽는다.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dental_ai.tracking import mlflow_run
from dental_ai.tracking.mlflow_run import MlflowRun, flatten_metrics, git_state


class FakeMlflow(SimpleNamespace):
    """mlflow 모듈 대신.  부른 함수와 인자를 calls에 적는다."""

    def __init__(self) -> None:
        super().__init__(calls=[])

    def _call(self, name: str, *args, **kw) -> None:
        self.calls.append((name, args, kw))

    def set_experiment(self, name):
        self._call("set_experiment", name)

    def start_run(self, run_name=None):
        self._call("start_run", run_name=run_name)
        return SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    def end_run(self, status="FINISHED"):
        self._call("end_run", status=status)

    def log_params(self, params):
        self._call("log_params", params)

    def set_tags(self, tags):
        self._call("set_tags", tags)

    def log_metrics(self, metrics, step=None):
        self._call("log_metrics", metrics, step=step)

    def log_artifact(self, path, artifact_path=None):
        self._call("log_artifact", path, artifact_path=artifact_path)

    def log_text(self, text, artifact_file):
        self._call("log_text", text, artifact_file)

    def named(self, name: str) -> list[tuple]:
        return [c for c in self.calls if c[0] == name]

    def tags(self) -> dict:
        return {k: v for c in self.named("set_tags") for k, v in c[1][0].items()}


@pytest.fixture
def fake(monkeypatch) -> FakeMlflow:
    m = FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", m)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.invalid:5000")
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    return m


def release_dir(tmp_path: Path) -> Path:
    root = tmp_path / "ddh_ios-teethseg-full_v1"
    root.mkdir()
    (root / "meta.json").write_text(json.dumps({"dataset": "ios-teethseg-full", "version": "v1"}), encoding="utf-8")
    (root / "manifest.jsonl").write_text('{"asset_id": "a1"}\n', encoding="utf-8")
    return root


def test_without_tracking_uri_nothing_happens(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setitem(sys.modules, "mlflow", None)          # import mlflow면 ImportError가 난다
    with MlflowRun("exp", run_name="r") as run:
        assert not run.enabled
        run.log_params({"lr": 1e-3})
        run.set_tags({"a": 1})
        run.log_metrics({"val/score": 0.5}, step=1)
        run.log_artifact(tmp_path / "없는 파일.pt", "checkpoints")
        run.log_code(Path(__file__))
        run.log_ddh_release(tmp_path / "없는 릴리스")
    assert run.run_id is None


def test_tracking_uri_without_mlflow_says_how_to_fix(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.invalid:5000")
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match="mlflow-skinny"):
        with MlflowRun("exp"):
            pass


def test_one_run_with_params_tags_metrics_artifacts(fake: FakeMlflow, tmp_path: Path) -> None:
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights")
    root = release_dir(tmp_path)
    with MlflowRun("ddh-toothseg-test", run_name="run_a") as run:
        assert run.run_id == "run-1"
        run.log_params({"lr": 0.002, "out": tmp_path, "cache": [tmp_path / "c"], "features": ("xyz", "jaw")},
                       exclude={"out"})
        run.log_ddh_release(root)
        run.log_ddh_release(None)
        run.log_metrics({"train/ce": np.float32(0.25)}, step=1)
        run.log_metrics({}, step=1)                             # 빈 dict는 보내지 않는다
        run.log_artifact(ckpt, "extra")
        run.log_checkpoint(ckpt)
        run.set_tags({"skip": None, "resumed_from_epoch": 3})

    assert fake.named("set_experiment") == [("set_experiment", ("ddh-toothseg-test",), {})]
    assert fake.named("start_run") == [("start_run", (), {"run_name": "run_a"})]
    assert fake.named("log_params")[0][1][0] == {"lr": 0.002, "cache": [str(tmp_path / "c")], "features": ["xyz", "jaw"]}
    tags = fake.tags()
    assert tags["ddh_release"] == "ios-teethseg-full@v1"
    assert tags["ddh_manifest_sha256"] == mlflow_run.sha256_file(root / "manifest.jsonl")
    assert tags["resumed_from_epoch"] == "3" and "skip" not in tags
    assert tags["sha256/checkpoints/best.pt"] == mlflow_run.sha256_file(ckpt)
    metrics = fake.named("log_metrics")
    assert len(metrics) == 1 and metrics[0][1][0] == {"train/ce": 0.25} and metrics[0][2] == {"step": 1}
    assert fake.named("log_artifact") == [("log_artifact", (str(ckpt),), {"artifact_path": "extra"}),
                                          ("log_artifact", (str(ckpt),), {"artifact_path": "checkpoints"})]
    assert fake.calls[-1] == ("end_run", (), {"status": "FINISHED"})


def test_experiment_name_from_environment(fake: FakeMlflow, monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "from-env")
    with MlflowRun("default-name"):
        pass
    assert fake.named("set_experiment")[0][1] == ("from-env",)


def unset_multipart_env(monkeypatch) -> None:
    """multipart 변수를 지운다.  delenv는 원래 없던 변수를 되돌리지 않으므로 setenv를 먼저 해서 끝나면 지워지게 한다."""
    for name in mlflow_run.PROXY_MULTIPART_DEFAULTS:
        monkeypatch.setenv(name, "unset-by-test")
        monkeypatch.delenv(name)


def test_proxy_multipart_off_by_default_keeps_user_value(fake: FakeMlflow, monkeypatch) -> None:
    unset_multipart_env(monkeypatch)
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")         # 사용자가 둔 값
    with MlflowRun("exp"):
        assert os.environ["MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD"] == "false"
        assert os.environ["MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD"] == "true"


def test_without_tracking_uri_multipart_env_untouched(monkeypatch) -> None:
    unset_multipart_env(monkeypatch)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with MlflowRun("exp"):
        pass
    assert not set(mlflow_run.PROXY_MULTIPART_DEFAULTS) & set(os.environ)


@pytest.mark.parametrize("error, status", [(RuntimeError("boom"), "FAILED"), (KeyboardInterrupt(), "KILLED"),
                                           (SystemExit(1), "FAILED"), (SystemExit(0), "FINISHED")])
def test_run_status_follows_how_the_block_ended(fake: FakeMlflow, error: BaseException, status: str) -> None:
    with pytest.raises(type(error)):
        with MlflowRun("exp"):
            raise error
    assert fake.calls[-1] == ("end_run", (), {"status": status})


def test_flatten_metrics_keeps_numbers_only() -> None:
    scored = {"grey": {"miou": 0.9, "n_gt": np.int64(12), "iou": [0.1, 0.2], "ok": True, "name": "x",
                       "per_threshold": {0.5: 0.8, float(np.arange(0.5, 1.0, 0.05)[2]): 0.7}},
              "colour": {"miou": np.float64(0.85)}}
    assert flatten_metrics(scored, "val") == {"val/grey/miou": 0.9, "val/grey/n_gt": 12.0,
                                              "val/grey/per_threshold/0.5": 0.8, "val/grey/per_threshold/0.6": 0.7,
                                              "val/colour/miou": 0.85}
    assert flatten_metrics({"loss": 1}) == {"loss": 1.0}


# ------------------------------------------------------------------ git
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git이 없다")


def make_repo(path: Path) -> Path:
    path.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True)
    run("init", "-q", "-b", "main")
    (path / "train.py").write_text("print('v1')\n", encoding="utf-8")
    run("add", "train.py")
    run("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "v1")
    return path


@needs_git
def test_git_state_commit_dirty_and_diff(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    clean = git_state(repo)
    assert clean.commit == head and clean.dirty is False and clean.diff == ""
    (repo / "notes.txt").write_text("추적하지 않는 파일은 dirty가 아니다\n", encoding="utf-8")
    assert git_state(repo).dirty is False
    (repo / "train.py").write_text("print('v2')\n", encoding="utf-8")
    dirty = git_state(repo)
    assert dirty.dirty is True and "+print('v2')" in dirty.diff
    assert git_state(tmp_path) is None                         # 저장소 밖


@needs_git
def test_git_state_without_git_reads_head(tmp_path: Path, monkeypatch) -> None:
    repo = make_repo(tmp_path / "repo")
    head = git_state(repo).commit

    def no_git(*_a, **_k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(mlflow_run, "_git", no_git)
    (repo / "sub").mkdir()
    assert git_state(repo / "sub").commit == head              # 하위 폴더에서도 저장소를 찾는다
    assert git_state(repo).dirty is None
    subprocess.run(["git", "-C", str(repo), "pack-refs", "--all"], check=True)
    assert not (repo / ".git/refs/heads/main").exists()
    assert git_state(repo).commit == head                      # packed-refs에서


@needs_git
def test_log_code_tags_and_diff(fake: FakeMlflow, tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    (repo / "train.py").write_text("print('v2')\n", encoding="utf-8")
    with MlflowRun("exp") as run:
        run.log_code(repo / "train.py", modules=[mlflow_run])
    tags = fake.tags()
    assert tags["sha256/trainer"] == mlflow_run.sha256_file(repo / "train.py")
    assert tags["trainer_commit"] == git_state(repo).commit and tags["trainer_dirty"] == "True"
    assert tags["sha256/dental_ai.tracking.mlflow_run"] == mlflow_run.sha256_file(Path(mlflow_run.__file__))
    assert "dental_ai_version" in tags
    texts = {c[1][1]: c[1][0] for c in fake.named("log_text")}
    assert "+print('v2')" in texts["code/trainer.diff"]


# ------------------------------------------------------------------ 진짜 mlflow
def test_real_mlflow_file_store(tmp_path: Path, monkeypatch) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")     # MLflow 3은 file store를 막아 둔다 (테스트만)
    unset_multipart_env(monkeypatch)
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights")
    with MlflowRun("dental-ai-test", run_name="smoke") as run:
        run.log_params({"lr": 0.002})
        run.log_ddh_release(release_dir(tmp_path))
        for step in (1, 2):
            run.log_metrics({"val/score": 0.5 * step}, step=step)
        run.log_checkpoint(ckpt)
    got = mlflow.MlflowClient().get_run(run.run_id)
    assert got.info.status == "FINISHED"
    assert got.data.params == {"lr": "0.002"} and got.data.tags["ddh_release"] == "ios-teethseg-full@v1"
    history = mlflow.MlflowClient().get_metric_history(run.run_id, "val/score")
    assert [(m.step, m.value) for m in history] == [(1, 0.5), (2, 1.0)]
    assert [f.path for f in mlflow.MlflowClient().list_artifacts(run.run_id, "checkpoints")] == ["checkpoints/best.pt"]
    # mlflow가 서버 대신 S3로 바로 보낼지 정하는 값 (mlflow_artifacts_repo: 값이 있으면 서버에 묻지 않는다)
    from mlflow.environment_variables import (MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD,
                                              MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD)
    for var in (MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD, MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD):
        assert var.is_set() and var.get() is False
