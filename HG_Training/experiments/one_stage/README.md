# One-stage 실험

clean 체크포인트나 teacher 없이 원본 페이지에 증강을 적용해 처음부터 학습한다. GT는 원본 annotation으로 만든다. `train_one_stage.ipynb`에서 실험 폴더를 고른다.

```python
experiment_dir = project / 'experiments/one_stage/finetune'
```

각 폴더에 `experiment.json`, `model.json`, `loss.json`, `preprocessing.json`, `target.json`, `evaluation.json`, `augmentation.json`이 있다. 새 실험은 폴더를 복사한 뒤 안의 JSON을 고쳐서 만든다.

## 실험

- `finetune`: `models/clean/HG_4` 구조를 처음부터 학습한다. clean 가중치는 쓰지 않는다.
- `IBN`: stem의 stride conv 2개 뒤에 IBN(일부 채널 InstanceNorm, ratio 0.5)을 넣는다. `models/one_stage/HG_4_IBN`.
- `attention`: 32×32 latent에 self-attention 1블록을 넣는다. `models/clean/HG_6.1` 구조를 쓴다.
- `LCN`: 입력에 local contrast normalization을 적용한다. `models/one_stage/HG_4_LCN`.
- `consistency`: 모델은 `finetune`과 같고, 입력 페이지와 원본 페이지의 heatmap 사이에 JSD consistency loss를 더한다. `losses/heatmap_vq_consistency`, `training/strategies/one_stage_consistency.py`.
- `hrnet_w32`, `segformer_b1`, `stacked_hourglass`: 비교용 모델. `models/one_stage/` 아래의 같은 이름 패키지를 쓴다.

`IBN`, `attention`, `LCN`, `consistency`는 모두 `finetune`에서 한 가지만 바꾼 실험이다.

## 증강

위 실험의 학습 증강은 AugMix(prob 0.5)다.

```json
{
  "source": "../../../augment_config/augmix.py",
  "parameters": {"prob": 0.5, "severity": 3, "width": 3, "depth": -1, "alpha": 1.0},
  "resources": [],
  "val_seed": 0
}
```

- `test/`: 같은 실험에 RoDLA 왜곡 7종(`augment_config/augmentation_1.py`)을 적용한다.
- `test_sev1/`: `consistency`에 같은 왜곡을 severity 1로 적용한다.

두 폴더의 실험은 노트북의 `resources`에 배경 이미지 경로를 넣어야 한다.

```python
resources = {'background_dir': '/path/to/Background.zip'}
```

적용 여부는 증강 코드 안에서 판단한다. 데이터셋은 항상 `degrade()`를 호출하고, 증강이 원본이나 변형 이미지를 반환한다. 학습은 샘플과 epoch마다 난수를 새로 넘기므로 적용 여부와 왜곡이 매 epoch 달라지고, 검증은 샘플마다 고정된 난수를 넘기므로 매 epoch 같다. `prob`는 샘플별 적용 확률이며 epoch마다 정확한 개수를 보장하지는 않는다.

`source` 같은 상대 경로는 선택한 `experiment.json`의 폴더 기준이다.

## 재개

같은 one-stage 체크포인트에서만 이어간다. 증강 설정도 체크포인트에서 복원하므로, 확률을 바꾸려면 새 실험으로 시작한다.
