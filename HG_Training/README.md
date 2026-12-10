# HG_Training

문서 페이지에서 레이아웃 경계 heatmap을 예측하는 Heatmap Generator(HG)를 학습, 평가, export하는 코드다. 모델과 loss 구현은 역할별 폴더에 두고, 실험마다 JSON으로 조합을 고른다.

## 학습 방식

- clean: 원본 페이지로 학습한다. `train_clean.ipynb`, `experiments/clean/`.
- degraded: 학습을 마친 clean 체크포인트의 모델·전처리·GT 정의와 가중치를 물려받고, 증강한 페이지에서 복구 모듈을 학습한다. clean 모델은 teacher로 고정한다. `train_degraded.ipynb`, `experiments/degraded/`.
- one-stage: clean 체크포인트나 teacher 없이 원본 페이지에 증강을 섞어 처음부터 학습한다. `train_one_stage.ipynb`, `experiments/one_stage/`. 실험별 설명은 [experiments/one_stage/README.md](experiments/one_stage/README.md)에 있다.

세 방식 모두 원본 이미지 ZIP 하나를 받아 증강을 실시간으로 적용한다. 미리 왜곡해 둔 ZIP은 학습에 쓰지 않는다.

## 설치

Python 3.10 이상이 필요하다.

```bash
pip install -r requirements.txt
```

- `segformer_b1`, `stacked_hourglass` 실험은 실험 폴더의 `requirements.txt`가 추가 패키지를 지정한다. one-stage 학습 노트북이 함께 설치한다.
- `augment_config/augmentation_1.py`는 `ocrodeg`와 OpenCV가 없으면 처음 불러올 때 설치한다.

## 실행

노트북을 열어 경로를 지정하고 위에서부터 실행한다.

- `train_clean.ipynb`, `train_degraded.ipynb`, `train_one_stage.ipynb`: 학습과 재개. epoch마다 검증을 함께 수행한다.
- `post_training/evaluate.ipynb`: 체크포인트 하나를 여러 테스트 ZIP으로 평가한다. 테스트 이미지에는 증강을 적용하지 않는다.
- `post_training/export.ipynb`: 체크포인트에서 배포용 모델 패키지를 꺼낸다.
- `convert_results.ipynb`: 이전 형식의 결과 폴더를 현재 체크포인트 형식으로 바꾼다.

학습 노트북에서 정하는 값은 다음과 같다.

- `experiment_dir`: 실험 폴더.
- `train_zip`, `val_zip`: 학습·검증 ZIP. 한 ZIP에 함께 있으면 `val_zip = train_zip`.
- `results_root`: 결과 폴더. 새 학습은 비어 있는 폴더여야 한다.
- `resume_checkpoint`: 이어서 학습할 때 `last.pt`.
- `clean_checkpoint`: degraded를 새로 시작할 때 clean의 `best.pt`.
- `resources`: 증강이 요구하는 외부 자료. `augmentation_1`을 쓰는 실험은 `{'background_dir': 배경 ZIP 또는 폴더}`.
- `local_cache`: ZIP이 네트워크·클라우드 드라이브에 있을 때 복사해 둘 로컬 폴더.
- `training`: batch size, seed, optimizer, scheduler, gradient clipping.
- `execution`: epoch 수, worker 수, device, 캐시 폴더, 로그 간격, 보관할 체크포인트 수.

모델 구조나 loss 계수는 노트북이 아니라 실험 폴더의 JSON에서 바꾼다.

노트북이 만드는 설정 JSON으로 스크립트를 직접 실행할 수도 있다.

```bash
python train.py --settings run_settings.json
python evaluate.py --settings evaluation_settings.json
python predict.py --checkpoint results/best.pt --image page.png --output prediction --device cuda
python export.py --checkpoint results/best.pt --output deployment
```

## 폴더 구성

```text
experiments/<방식>/<실험>/   실험 설정 JSON
models/clean/               clean 모델 패키지 (HG_4, HG_6.1)
models/degraded/            복구 모델 패키지 (messenger, code_transformer, finetune)
models/one_stage/           one-stage 전용 모델 패키지 (HG_4_IBN, HG_4_LCN, hrnet_w32, segformer_b1, stacked_hourglass)
losses/                     loss 패키지
targets/                    GT heatmap 생성
augment_config/             증강 구현 (AugMix, RoDLA 왜곡)
datasets/                   샘플 구성, 원본 이미지와 증강의 결합, 증강 캐시
training/                   공통 Trainer, 실험 로더, 학습 전략
evaluation/                 지표 계산과 테스트 평가
hgtraining/                 데이터 기본 연산, 체크포인트, 소스 보존, 추론, export
post_training/              평가·export 노트북과 그 실행 코드
```

## 실험 설정

`experiment.json`은 구현의 상대 경로와 같은 폴더의 설정 파일을 고른다. 경로는 그 JSON이 있는 폴더 기준이다.

```json
{
  "stage": "one_stage",
  "model": {"package": "../../../models/clean/HG_4", "config": "model.json"},
  "loss": {"package": "../../../losses/heatmap_vq", "config": "loss.json"},
  "target": {"source": "../../../targets/heatmap_1.py", "config": "target.json"},
  "preprocessing": "preprocessing.json",
  "evaluation": {"source": "../../../evaluation/heatmap.py", "config": "evaluation.json"},
  "strategy": "../../../training/strategies/one_stage.py",
  "augmentation": "augmentation.json"
}
```

- `model.json`: 모델 구조와 VQ 설정.
- `loss.json`: loss 계수.
- `preprocessing.json`: canvas 크기, 정규화, 패딩, 보간.
- `target.json`: GT heatmap 파라미터.
- `evaluation.json`: 지표 목록, `best.pt`를 고르는 지표와 방향.
- `augmentation.json`: 증강 소스, 파라미터, 필요한 자료 이름, 검증 seed. degraded와 one-stage에만 있다.

각 실험의 JSON은 그 폴더에만 두고 다른 실험의 JSON을 참조하지 않는다. degraded는 `preprocessing`과 `target`을 clean 체크포인트에서 물려받는다.

증강 적용 확률은 `augmentation.json`의 `parameters.prob`로 증강 구현에 그대로 넘긴다. 학습은 seed·epoch·샘플 번호로, 검증은 `val_seed`·샘플 번호로 난수를 정하므로 worker 수와 무관하게 재현된다.

## 구현 추가

구현을 공용 폴더에 추가하고 실험 폴더를 새로 만들어 `experiment.json`에서 고른다.

- 모델: `models/<방식>/<이름>/` 패키지를 만든다. `__init__.py`가 `resolve_configuration(values)`, `create_model(settings)`, `predict(model, image, valid=None)`, `prepare_image`, `valid_mask`, `HeatmapPredictor`를 제공한다. clean과 one-stage 모델은 `resolve_io(settings, values)`도 제공하고, degraded 모델은 clean generator를 받아 구성하며 `initialize(model, teacher)`를 제공한다.
- loss: `losses/<이름>/` 패키지가 `create_criterion(config)`를 제공한다.
- GT: `targets/`에 `HeatmapConfig`를 가진 파일을 추가한다.
- 증강: `augment_config/`에 `AugmentConfig`와 `degrade(image, rng, config)`를 가진 파일을 추가한다. 페이지 크기를 바꾸지 않아야 한다.
- 지표: `create_metrics(config)`를 제공하는 파일을 `evaluation/`에 추가한다.
- 학습 전략: `training/strategies/`에 `create_strategy(model, criterion, training, context)`를 제공하는 파일을 추가한다. 동결, parameter group, 여러 optimizer 같은 절차는 여기서 정한다.
- 추가 패키지: 실험 폴더에 `requirements.txt`를 두고, 평가에도 필요하면 `post_training/requirements/<방식>/<모델 패키지>.txt`에 적는다.

## 데이터

COCO 주석과 페이지 이미지를 담은 ZIP 또는 폴더를 읽는다. 주석 경로는 노트북의 `data`에서 정하며 기본은 `COCO/train.json`, `COCO/val.json`, `COCO/test.json`이다. 학습과 검증에 같은 페이지가 있으면 오류로 처리한다.

기본 모델은 256×256 입력을 받는다. 전처리가 원본을 512×512 canvas에 letterbox한 뒤 256×256으로 줄이고, 출력은 2×128×128 heatmap이다.

## 결과와 재개

`results_root`에 다음 파일이 생긴다.

- `config.json`, `execution.json`: 확정된 실험 구성과 실행 설정.
- `metrics.csv`: epoch별 학습·검증 지표.
- `validation_preview.png`: 검증 첫 샘플의 예측과 GT.
- `last.pt`, `best.pt`: 마지막 epoch와 검증 지표가 가장 좋았던 epoch.
- `checkpoints/epoch_NNNNNN.pt`: 최근 `keep_recent`개의 epoch.

체크포인트 하나에 선택한 모델·loss·GT·증강·지표·전략의 소스와 확정된 설정, 가중치, optimizer·scheduler·난수 상태가 들어 있다. 재개, 평가, 추론, export는 디스크의 실험 JSON을 다시 읽지 않고 체크포인트에 저장된 소스를 쓴다.

재개는 `resume_checkpoint`만 지정한다. epoch 수, worker 수, 캐시 폴더, 로그 간격, 보관 개수는 바꿀 수 있고, 모델·loss·batch size·seed·optimizer는 바꿀 수 없다. 데이터와 자료의 내용, 라이브러리 버전과 device가 처음 실행과 같은지 확인한다.

학습 중에는 결과 폴더에 `.training.lock`이 생긴다. 프로세스가 강제 종료되어 남았다면, 그 폴더를 쓰는 학습이 없는지 확인한 뒤 직접 지운다.

## 배포 패키지

`export.py`나 `post_training/export.ipynb`가 만드는 폴더는 학습 코드 없이 import해서 쓴다.

```text
deployment/
├─ heatmap_generator/   모델, 설정 클래스, 전처리, predictor
├─ model.pt             state_dict
├─ config.json          확정된 모델·전처리 설정
└─ requirements.txt
```

```python
from heatmap_generator import HeatmapPredictor
predictor = HeatmapPredictor.from_pretrained('/path/to/deployment', device='cuda')
result = predictor('/path/to/page.png')
heatmaps, geometry = result['heatmaps'], result['geometry']
```

degraded 모델의 패키지에는 물려받은 clean 소스가 `heatmap_generator/clean/`으로 함께 들어간다.

## 이전 결과 변환

`convert_results.ipynb` 또는 `python convert_results.py --source OLD --output NEW`가 이전 형식의 결과 폴더를 변환한다. 원본은 새 폴더의 `legacy/`에 그대로 둔다. 변환한 모델은 추론과 새 degraded 학습의 시작점으로 쓰며, 이전 학습을 이어서 하지는 않는다.
