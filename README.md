# dental-ai

* 치아 3D Segmentation 모델 개발을 목표로 한다.

## How to use?

저장소 루트에서 `pip install -e . --no-deps`로 설치하고 `dental_ai <명령>`으로 실행한다.
컨테이너(`docker compose exec hdl-app bash`)에는 이미 설치돼 있다 — 아래 예시는 저장소 루트(`/app`) 기준 경로다.

```bash
dental_ai --help                     # 명령 목록
dental_ai <명령> --help              # 명령별 인자

# 데이터셋 원본 -> data/ios/<데이터셋>/raw (label 내장 PLY) (dental_ai.dataset.ToothSegRawImport)
# 한 번만 한다.  지금의 raw는 이미 만들어 두었다 — 원본은 data/ios/<데이터셋>/_zips에서 다시 푼다
dental_ai import-raw 3d_iosseg --src <풀어 둔 3D-IOSSeg> --out data/ios/3d_iosseg

# raw PLY -> npz 캐시 (dental_ai.dataset.ToothSegPreProcessing)
dental_ai preprocess data/ios/teeth3ds data/ios/3d_iosseg data/ios/poseidon3d data/ios/cbct_ios_fusion_liu2023

# 전처리된 캐시를 스캔마다 그림으로 -> runs/preprocess_view/<스캔>.png (dental_ai.dataset.ToothSegPreProcessView)
dental_ai preprocess-view --cache data/ios/3d_iosseg/cache --name IOSSEG007_upper IOSSEG007_lower
dental_ai preprocess-view --cache data/ios/teeth3ds/cache --count 0      # 캐시 전부

# DentalDataHub 데이터셋 릴리스 (S3) -> data/ios/ddh_<데이터셋>_<버전>/cache, splits (dental_ai.dataset.DDHLoader)
# pip install boto3 (컨테이너에는 있다).  환경 변수: DDH_S3_ENDPOINT=http://<서버>:9000, DDH_TRAINER_ACCESS_KEY, DDH_TRAINER_SECRET_KEY
dental_ai ddh-fetch ios-teethseg-full v1

# 캐시 없이 item마다 S3에서 받기 (dental_ai.dataset.DDHStream.DDHStreamDataset, ToothSegDataset과 같은 item)
#   DDHStreamDataset("ios-teethseg-full", "v1", "train", ToothSegConfig())  # manifest만 읽고 디스크에 쓰지 않는다
# 처리량 확인 (worker 6개로 300개 item):
python -m dental_ai.dataset.DDHStream ios-teethseg-full v1 --items 300 --workers 6

# 받은 스캔을 브라우저에서 돌려 보기 -> runs/ddh_view/<데이터셋>_<버전>/<스캔>.html (dental_ai.visualizer.ddh_viewer)
# 보기: 3D / Color / Instance / FDI.  HTML 한 파일이라 화면 없는 서버에서 만들고 다른 PC에서 연다
dental_ai ddh-view ios-teethseg-full v1 --split val --count 4
```

데이터 구조는 `data/ios/README.md`에 있다.

## 실험 기록 (MLflow)

학습 스크립트는 `dental_ai.tracking.mlflow_run.MlflowRun`으로 MLflow에 기록한다. 환경 변수
`MLFLOW_TRACKING_URI`가 있을 때만 기록하고, 없으면 아무것도 하지 않는다 (mlflow도 import하지 않는다).

```python
from dental_ai.tracking.mlflow_run import MlflowRun, flatten_metrics

with MlflowRun("ddh-toothseg-<모델>", run_name=args.out.name) as run:   # MLFLOW_EXPERIMENT_NAME이 있으면 그 이름
    run.log_params(vars(args), exclude={"out"})                        # 경로처럼 PC마다 다른 값은 뺀다
    run.log_code(Path(__file__), modules=[ToothSegLoader])             # 코드 버전: SHA-256, git commit, 수정 diff
    run.log_ddh_release(args.ddh_release)                              # 릴리스 이름과 manifest SHA-256
    for ep in range(epochs):
        ...
        run.log_metrics({"val/score": score, **flatten_metrics(scored, "val")}, step=ep + 1)
    run.log_checkpoint(args.out / "best.pt")                           # checkpoints/best.pt + 그 SHA-256 태그
```

`pip install "mlflow-skinny==<서버와 같은 버전>"`. 무엇이 남는지는 `mlflow_run.py`의 docstring에 있다.
run을 열 때 `MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD`·`_DOWNLOAD`가 없으면 `false`로 둔다. 그래야 DDH 서버에서
500 MB 넘는 체크포인트도 서버를 거쳐 올라간다.
지금 쓰는 곳: PurePTv3 `train_toothseg.py`, segmentation3d `training/train.py`.