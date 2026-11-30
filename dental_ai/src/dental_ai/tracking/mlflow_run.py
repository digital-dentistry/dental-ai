"""MLflow 실험 기록.  학습 스크립트마다 같은 방식으로 붙인다.

환경 변수 MLFLOW_TRACKING_URI가 있을 때만 기록한다.  없으면 MlflowRun의 메서드는 아무것도 하지 않고
mlflow도 import하지 않는다.  그래서 mlflow를 깔지 않은 환경에서도 학습 코드가 그대로 돈다.

    MLFLOW_TRACKING_URI      기록할 서버 (예: http://<서버>:5000).  없으면 기록하지 않는다
    MLFLOW_EXPERIMENT_NAME   실험 이름.  없으면 학습 스크립트가 MlflowRun에 준 기본 이름
    MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD, MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD
                             run을 열 때 없으면 false로 둔다 (PROXY_MULTIPART_DEFAULTS).  이 프로세스 안에서
                             MlflowClient를 직접 써도 같이 적용된다

    pip install "mlflow-skinny==<서버와 같은 버전>"

학습 스크립트에서:

    from dental_ai.tracking.mlflow_run import MlflowRun, flatten_metrics

    with MlflowRun("ddh-toothseg-pureptv3", run_name=a.out.name) as run:
        run.log_params(vars(a), exclude={"out", "data_root"})     # 경로처럼 PC마다 다른 값은 뺀다
        run.log_code(Path(__file__), modules=[ToothSegLoader])
        run.log_ddh_release(a.ddh_release)                         # None이면 넘어간다
        for ep in range(start_ep, a.epochs):
            ...
            run.log_metrics({f"train/{k}": v for k, v in terms.items()}, step=ep + 1)
            run.log_metrics({"val/score": score, **flatten_metrics(scored, "val")}, step=ep + 1)
        run.log_checkpoint(a.out / "best.pt")

with 블록이 예외로 끝나면 run은 FAILED, Ctrl-C로 끝나면 KILLED, 정상이면 FINISHED로 닫힌다.

run에 남는 것:

    params     log_params로 넘긴 학습 인자
    tags       sha256/trainer        학습 스크립트 파일의 SHA-256
               sha256/<모듈 이름>    log_code(modules=...)로 넘긴 모듈 파일
               sha256/checkpoints/best.pt   log_checkpoint로 올린 파일.  다음 학습의 시작 가중치를 찾는 데 쓴다
               trainer_commit        학습 스크립트가 든 git 저장소의 HEAD
               trainer_dirty         커밋하지 않은 수정이 있는지 (추적하는 파일만 본다)
               dental_ai_commit      dental_ai가 든 git 저장소의 HEAD.  dental_ai_dirty도 같은 뜻
               dental_ai_version
               ddh_release           <데이터셋>@<버전>  (log_ddh_release)
               ddh_manifest_sha256   릴리스 manifest.jsonl의 SHA-256
    artifacts  code/trainer.diff     dirty일 때 git diff HEAD.  code/dental_ai.diff도 같다
               checkpoints/<파일>    log_checkpoint
               log_artifact로 넘긴 파일

git이 없는 컨테이너 (hdl-gpu)에서는 .git 폴더를 직접 읽어 commit만 남긴다.  dirty와 diff는 알 수 없다.
"""
from __future__ import annotations

import hashlib
import json
import numbers
import os
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, TracebackType

import dental_ai

TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
EXPERIMENT_ENV = "MLFLOW_EXPERIMENT_NAME"

# 서버가 체크포인트를 S3에 대신 올리는 구성(DDH의 ddh-mlflow)에서, mlflow는 500 MB 이상인 파일을 multipart로
# 올리고 받으려 한다.  이때 서버가 S3 주소(http://rustfs:9000)로 presigned URL을 주는데, 그 이름은 Docker 안에서만
# 풀려서 학습 PC에서는 실패한다 (PurePTv3 best.pt 약 550 MB).  그래서 기본으로 끄고 서버를 거쳐 한 번에 보낸다.
# 사용자가 값을 두었으면 그 값을 쓴다.
PROXY_MULTIPART_DEFAULTS = {"MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD": "false",
                            "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD": "false"}


def tracking_enabled() -> bool:
    """MLFLOW_TRACKING_URI가 있으면 True (기록한다)."""
    return bool(os.environ.get(TRACKING_URI_ENV))


class MlflowRun:
    """학습 한 번 = MLflow run 하나.  MLFLOW_TRACKING_URI가 없으면 모든 메서드가 아무것도 하지 않는다."""

    def __init__(self, default_experiment: str, run_name: str | None = None) -> None:
        self.enabled = tracking_enabled()
        self.experiment = os.environ.get(EXPERIMENT_ENV) or default_experiment
        self._run_name = run_name
        self._mlflow: ModuleType | None = None      # 열린 run이 있을 때만 mlflow 모듈
        self._run_id: str | None = None

    @property
    def run_id(self) -> str | None:
        """열었던 run의 ID.  기록하지 않으면 None."""
        return self._run_id

    def __enter__(self) -> MlflowRun:
        if not self.enabled:
            return self
        try:
            import mlflow
        except ImportError as e:
            raise ImportError(f"{TRACKING_URI_ENV}가 있는데 mlflow가 없다: pip install mlflow-skinny (서버와 같은 "
                              f"버전).  기록하지 않으려면 {TRACKING_URI_ENV}를 지운다") from e
        for name, value in PROXY_MULTIPART_DEFAULTS.items():
            os.environ.setdefault(name, value)
        mlflow.set_experiment(self.experiment)
        self._run_id = mlflow.start_run(run_name=self._run_name).info.run_id
        self._mlflow = mlflow
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        if self._mlflow is None:
            return
        if exc_type is None or (isinstance(exc, SystemExit) and exc.code in (None, 0)):
            status = "FINISHED"
        elif issubclass(exc_type, KeyboardInterrupt):
            status = "KILLED"
        else:
            status = "FAILED"
        self._mlflow.end_run(status=status)
        self._mlflow = None

    def log_params(self, params: Mapping[str, object], exclude: Iterable[str] = ()) -> None:
        """학습 인자 (예: vars(args)).  Path는 문자열로 바꾼다.  exclude의 키는 남기지 않는다."""
        if self._mlflow is None:
            return
        drop = set(exclude)
        self._mlflow.log_params({k: _plain(v) for k, v in params.items() if k not in drop})

    def set_tags(self, tags: Mapping[str, object]) -> None:
        """값이 None인 태그는 남기지 않는다."""
        if self._mlflow is None:
            return
        self._mlflow.set_tags({k: str(v) for k, v in tags.items() if v is not None})

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        if self._mlflow is None or not metrics:
            return
        self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path: Path | str, artifact_path: str | None = None) -> None:
        """파일 하나를 run의 artifact_path 폴더 아래로 올린다."""
        if self._mlflow is None:
            return
        self._mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_checkpoint(self, path: Path | str, artifact_path: str = "checkpoints") -> None:
        """체크포인트를 올리고 sha256/<artifact_path>/<파일 이름> 태그를 남긴다.

        다음 학습이 이 파일에서 시작하면 그 run의 sha256/init_from과 값이 같아서 어느 run에서 왔는지 찾을 수 있다.
        """
        if self._mlflow is None:
            return
        path = Path(path)
        self.log_artifact(path, artifact_path)
        self.set_tags({f"sha256/{artifact_path}/{path.name}": sha256_file(path)})

    def log_text(self, text: str, artifact_file: str) -> None:
        if self._mlflow is None:
            return
        self._mlflow.log_text(text, artifact_file)

    def log_code(self, trainer: Path | str, modules: Iterable[ModuleType] = ()) -> None:
        """학습 코드가 어느 버전인지: 학습 스크립트와 dental_ai의 git 상태, 넘긴 모듈 파일의 SHA-256."""
        if self._mlflow is None:
            return
        trainer = Path(trainer).resolve()
        tags: dict[str, object] = {"sha256/trainer": sha256_file(trainer), "dental_ai_version": dental_ai.__version__}
        for module in modules:
            tags[f"sha256/{module.__name__}"] = sha256_file(Path(module.__file__))
        for name, where in (("trainer", trainer.parent), ("dental_ai", Path(dental_ai.__file__).resolve().parent)):
            state = git_state(where)
            if state is None:
                continue
            tags[f"{name}_commit"] = state.commit
            tags[f"{name}_dirty"] = state.dirty
            if state.diff:
                self.log_text(state.diff, f"code/{name}.diff")
        self.set_tags(tags)

    def log_ddh_release(self, root: Path | str | None) -> None:
        """dental_ai ddh-fetch가 받은 릴리스 폴더 -> ddh_release, ddh_manifest_sha256 태그.  None이면 넘어간다."""
        if self._mlflow is None or root is None:
            return
        root = Path(root)
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.set_tags({"ddh_release": f"{meta['dataset']}@{meta['version']}",
                       "ddh_manifest_sha256": sha256_file(root / "manifest.jsonl")})


def flatten_metrics(tree: Mapping[object, object], prefix: str = "") -> dict[str, float]:
    """중첩 dict -> {"<prefix>/<키>/<키>": 값}.  숫자 (bool 제외)만 남기고 list와 문자열은 버린다.

        flatten_metrics({"grey": {"miou": 0.9, "iou": [...]}}, "val")  ->  {"val/grey/miou": 0.9}

    실수 키는 짧게 쓴다: np.arange로 만든 IoU 문턱 0.6000000000000001 -> "0.6".
    """
    out: dict[str, float] = {}
    for key, value in tree.items():
        text = f"{key:g}" if isinstance(key, float) else str(key)
        name = f"{prefix}/{text}" if prefix else text
        if isinstance(value, Mapping):
            out.update(flatten_metrics(value, name))
        elif isinstance(value, numbers.Real) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ git
@dataclass
class GitState:
    commit: str
    dirty: bool | None = None        # None: git이 없어 알 수 없다
    diff: str = ""                   # git diff HEAD (추적하는 파일의 수정)


def git_state(directory: Path) -> GitState | None:
    """directory가 든 git 저장소의 HEAD와 수정 여부.  저장소가 아니면 None."""
    root = _repo_root(Path(directory))
    if root is None:
        return None
    try:
        commit = _git(root, "rev-parse", "HEAD")
        status = _git(root, "status", "--porcelain", "--untracked-files=no")
        diff = _git(root, "diff", "HEAD") if status else ""
        return GitState(commit, bool(status), diff)
    except (OSError, subprocess.CalledProcessError):
        commit = _read_head(root)
        return GitState(commit) if commit else None


def _git(root: Path, *args: str) -> str:
    # safe.directory: 컨테이너에 bind mount한 저장소는 소유자가 달라 git이 거부한다.  읽기만 한다
    return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), *args], capture_output=True,
                          check=True, text=True, encoding="utf-8", errors="replace").stdout.strip()


def _repo_root(directory: Path) -> Path | None:
    for d in (directory, *directory.parents):
        if (d / ".git").exists():
            return d
    return None


def _read_head(root: Path) -> str | None:
    """git 없이 .git/HEAD -> commit.  worktree처럼 .git이 파일이면 None."""
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head or None                          # detached HEAD
        ref = head[len("ref: "):]
        if (git / ref).is_file():
            return (git / ref).read_text(encoding="utf-8").strip()
        packed = git / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return None


def _plain(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
