# Detector_Training

문서 레이아웃 검출기를 PubLayNet으로 단계별 학습하고 평가하는 코드다. 모델, loss, 증강 같은 구현은 역할별 폴더에 두고, 실험마다 JSON으로 조합을 고른다.

## 모델

- `RCNN`: Faster R-CNN. ResNet 블록 [1, 2, 2, 1], FPN 128채널. torchvision [COCO_V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) 가중치에서 시작한다.
- `DETR`: Deformable DETR. ResNet 블록 [1, 2, 2, 1], 3개 스케일, 인코더·디코더 각 2층. OpenMMLab [50 epoch COCO](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/deformable_detr/metafile.yml) 가중치에서 시작한다.
- `Swin_Faster_RCNN`: Swin 블록 [1, 2, 2, 0], FPN 64채널. COCO Swin 백본과 torchvision COCO Faster R-CNN의 호환되는 검출부에서 시작한다.

공식 가중치는 `clean_native`를 새로 시작할 때만 내려받는다. 클래스 수에 묶인 출력층은 문서 5개 클래스(text, title, list, table, figure)에 맞춰 새로 초기화한다.

## 학습 단계

각 단계는 앞 단계의 체크포인트에서 시작한다.

- `clean_native`: 공식 COCO 가중치에서 시작. 종횡비 유지, 짧은 변 800, 긴 변 최대 1333.
- `clean_512`: `clean_native`에서 시작. 512×512 흰색 중앙 패딩 입력.
- `augmented_native`: `clean_native`에서 시작. RoDLA 왜곡 7종 중 하나를 40% 확률로 적용(severity 3).
- `augmented_native_sev1`: 위와 같고 severity 1.
- `augmented_native_augmix`: `clean_native`에서 시작. AugMix를 40% 확률로 적용.
- `augmented_512`, `augmented_512_augmix`: `clean_512`에서 시작. 512×512 입력에 같은 증강.
- `fusion`, `fusion_sev1`, `fusion_augmix`: `clean_512`에서 시작. 증강에 더해 고정된 HG의 heatmap을 검출기 특징에 결합한다.

검증은 모든 단계에서 증강 없이 수행하고, 원본 페이지 좌표계에서 최대 100개 검출로 COCO bbox AP를 계산한다.

## 설치

Python 3.10 이상이 필요하다.

```bash
pip install -r requirements.txt
```

실험마다 추가 패키지가 다르다. DETR은 SciPy, RoDLA 증강 단계는 `ocrodeg`와 OpenCV를 쓴다. 학습 노트북이 선택한 실험의 `requirements`를 자동으로 설치하며, 직접 설치하려면 다음을 실행한다.

```bash
python install_requirements.py --experiment experiments/RCNN/augmented_512/experiment.json
```

## 실행

`train.ipynb`와 `evaluate.ipynb`를 이 폴더에서 열어 위에서부터 실행한다. 경로는 노트북 셀에서 지정한다.

학습 노트북에서 정하는 값은 다음과 같다.

- `baseline`, `stage`: `experiments/<baseline>/<stage>/`를 고른다.
- `dataset_zip`, `val_zip`: 학습·검증 ZIP. 한 ZIP에 함께 있으면 `val_zip = dataset_zip`.
- `background_zip`: RoDLA 증강의 배경 합성에 쓰는 ZIP 또는 폴더.
- `results_root`: 결과 폴더. 새 학습은 비어 있는 폴더여야 한다.
- `parent_checkpoint`: `clean_native` 이외의 단계를 새로 시작할 때 시작 단계의 `best.pt`.
- `resume_checkpoint`: 끊긴 학습을 이어갈 때 그 실험의 `epoch_N.pt`.
- `hg_checkpoint`: fusion 단계를 새로 시작할 때 HG 학습 체크포인트.
- `local_cache`: ZIP이 네트워크·클라우드 드라이브에 있을 때 복사해 둘 로컬 폴더.
- `epochs`, `learning_rate`, `batch_size`, `val_batch_size`, `num_workers`, `device`와 optimizer·scheduler 설정.

노트북은 이 값들을 설정 JSON으로 만들어 `train.py --settings`에 넘긴다. 평가도 같은 방식으로 `evaluate.py --settings`를 호출한다.

## 폴더 구성

```text
experiments/<모델>/<단계>/   실험 설정 JSON
detectors/                  검출기 구현
weight_readers/             공식 가중치와 앞 단계 체크포인트를 읽는 초기화
losses/                     loss 구현
targets/                    정답 생성
datasets/                   데이터 로더, 입력 전처리, COCO 평가
augment_config/             증강 구현 (RoDLA 왜곡, AugMix)
fusion/                     HG heatmap 결합
training/                   학습 루프, 체크포인트, 결과 기록, 학습 전략
compatibility/              모델 이름을 바꾸기 전에 저장한 체크포인트 읽기
requirements/               실험별 추가 패키지 목록
```

## 실험 설정

`experiment.json`은 같은 폴더의 설정 파일을 고른다. 각 설정의 `builder`는 `모듈.경로:클래스나함수` 형식으로 구현을 가리킨다.

- `model.json`: 검출기 구현과 백본 구성, 정규화, 배치 패딩 단위.
- `initialization.json`: 시작 가중치. `clean_native`는 공식 가중치와 로더, 이후 단계는 시작 단계 이름.
- `data.json`: 데이터 로더와 클래스 순서.
- `input.json`: 페이지 크기, 패딩, 보간 방식.
- `target.json`: 정답 생성 함수.
- `loss.json`: loss 구현과 계수.
- `strategy.json`: 배치의 forward, 역전파, optimizer 갱신을 맡는 구현.
- `evaluation.json`: 검증 구현과 지표, `best.pt`를 고르는 `monitor`와 `mode`.
- `augmentation.json`: 증강 구현의 경로와 파라미터. 증강 단계에만 있다.
- `extension.json`: fusion 단계의 HG 로더와 특징 결합 모듈.

에포크, 배치 크기, 학습률, optimizer, scheduler, 경로는 노트북에서 정한다.

한 실험의 값만 바꾸려면 그 실험 폴더의 JSON을 고친다. 비교 실험을 따로 남기려면 실험 폴더를 복사해 새 이름을 붙이고 노트북에서 고른다.

## 구현 추가

- 검출기: `detectors/`에 `builder(num_classes, **parameters)`로 만들 수 있는 모듈을 추가한다. RGB 이미지(0–1), 픽셀 단위 xyxy 박스, 1부터 시작하는 클래스 ID를 받는다. 학습 때는 loss가 받을 출력을, 검증 때는 샘플별 `boxes`, `labels`, `scores`를 반환한다. fusion을 지원하려면 특징 결합 위치에서 `transform_features(features, padded_canvas_shape)`를 호출한다.
- 공식 가중치 로더: `weight_readers/`에 `load(model, config)`를 추가하고 `initialization.json`의 `loader`로 고른다.
- loss: `nn.Module`로 작성한다. 기본 전략은 `criterion(model(samples), samples)`의 스칼라를 역전파한다.
- 학습 전략: `builder(model, criterion, settings, device, **parameters)`로 만든다. `train_batch`, `end_epoch`, `state_dict`, `load_state_dict`를 제공한다.
- 검증: `builder(dataset, **parameters)`로 만든다. `update(samples, predictions)`로 누적하고 `compute()`에서 지표 딕셔너리를 반환한다.
- 증강: `augment_config/`에 `AugmentConfig(**parameters)`와 `degrade(image, rng, config)`를 제공하는 파일을 추가한다. 반환하는 RGB 페이지의 크기를 유지해야 한다. 적용 확률은 증강 안에서 판단한다.
- 추가 패키지: requirements 파일을 만들고 해당 실험 `experiment.json`의 `requirements`에 경로를 넣는다.

구현을 추가한 뒤 `experiments/<모델>/<단계>/`에 설정 JSON을 만들어 `builder`로 연결한다.

## 데이터

COCO 주석과 페이지 이미지를 담은 ZIP을 그대로 읽는다. 기본 주석은 `COCO/train.json`, `COCO/val.json`, `COCO/test.json`이다.

이미지는 COCO `file_name`으로 찾는다. `train/`, `val/`, `PNG/train/`, `PNG/val/`, 공용 `PNG/` 아래에 있어도 되고, ZIP 전체가 상위 폴더로 감싸져 있어도 된다. 경로 끝이나 파일명으로 찾을 때는 후보가 하나여야 한다.

압축을 풀어 둔 COCO 폴더를 쓰려면 `data.json`의 `builder`를 `datasets.publaynet:configure_data`로 바꾸고 split별 `annotations`와 `images`를 지정한다.

## 결과

`results_root`에 다음 파일이 생긴다.

- `settings.json`, `config.json`: 실행 설정과 실험 구성. 기존 폴더에서 재개한 설정은 `resume_settings.json`.
- `initial_metrics.json`: 첫 optimizer step 전에 측정한 검증 지표.
- `train.log`: 배치별 loss.
- `metrics.csv`: epoch별 소요 시간, 학습률, 평균 loss, 검증 지표.
- `val_epoch_000N.json`: epoch별 COCO AP·AR와 클래스별 AP.
- `epoch_N.pt`: epoch별 체크포인트. `keep_recent`가 0이면 모두 보관한다.
- `best.pt`: 선택한 검증 지표가 가장 좋았던 epoch.

체크포인트에는 검출기 가중치, 실험 구성, 초기화 출처, 학습 상태와 난수 상태가 들어 있다. 재개는 저장된 구성과 현재 설정이 같은지 확인하고 optimizer, scheduler, AMP scaler를 복원한다. fusion 체크포인트는 HG 정의와 가중치를 함께 담으므로 평가와 재개에 HG 파일이 따로 필요 없다.

## 보조 스크립트

- `pack_results.py --results 결과폴더 [--hg-checkpoint HG.pt]`: HG를 담지 않은 채 저장된 fusion 체크포인트에 HG 정의를 넣는다. 원본은 `original_checkpoints/`에 남긴다.
- `record_results.py --results 결과폴더 [--notebook 노트북.ipynb]`: 체크포인트와 노트북 출력에서 `metrics.csv`, `train.log`, 검증 JSON을 다시 만든다.
