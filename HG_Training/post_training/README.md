# 평가와 export

학습 노트북과 독립으로 실행하는 평가·export 도구다.

- `evaluate.ipynb`: 테스트 ZIP 여러 개를 평가한다.
- `export.ipynb`: 학습 체크포인트를 배포용 패키지로 내보낸다.
- `notebook.py`: 패키지 설치, 실행 설정 전달, 로그 표시.
- `runner.py`: 설정의 `implementation`이 가리키는 Python 파일을 불러와 실행한다.
- `checkpoint_formats/`: 작업별 구현.
  - `hg_mse.py`: ZIP별 heatmap MSE를 `evaluation/ZIP이름.json`에 저장한다.
  - `hg_visualization.py`: ZIP별로 앞의 몇 장을 입력·GT·예측 그림으로 `evaluation/ZIP이름_visualization/`에 저장한다.
  - `hg_training.py`: `evaluate.py`와 `export.py`를 호출한다. 평가는 체크포인트의 `evaluation.json` 지표를 계산한다.

평가는 체크포인트에 저장된 모델·전처리·GT 정의를 쓰고, 테스트 이미지에 증강을 적용하지 않는다. 같은 이름의 결과 파일은 덮어쓴다. export 출력 경로는 아직 없는 폴더여야 한다.

설정의 `local_cache`에 로컬 폴더를 지정하면 테스트 ZIP을 그 폴더에 한 번 복사해 두고 읽는다. 원본의 경로, 크기, 수정 시각이 같으면 복사본을 다시 쓴다.

## 명령줄 실행

```bash
python -m post_training.runner --operation evaluate --source /path/to/HG_Training --settings evaluation_settings.json
python -m post_training.runner --operation export --source /path/to/HG_Training --settings export_settings.json
```

```json
{
  "implementation": "post_training/checkpoint_formats/hg_mse.py",
  "checkpoint": "/path/to/results/best.pt",
  "output": "/path/to/results/evaluation",
  "device": "cuda",
  "batch_size": 64,
  "num_workers": 4,
  "local_cache": null,
  "inputs": [
    {"zip": "/path/to/test_A.zip", "annotations": "COCO/test.json"},
    {"zip": "/path/to/test_B.zip", "annotations": "COCO/test.json"}
  ]
}
```

## 구현 추가

`checkpoint_formats/`에 파일을 추가하고 필요한 작업의 함수만 구현한다.

```python
def evaluate(settings, context):
    # settings: checkpoint, inputs, output, batch_size, num_workers, device 등
    # context['source']: HG_Training 경로
    # context['settings_path']: 실행 설정 JSON 경로
    ...

def export(settings, context):
    ...
```

노트북 설정의 `implementation`을 새 파일로 바꾼다. 상대 경로는 `source` 기준이다. 추가 패키지가 필요하면 requirements 파일을 만들어 `run(..., requirements='새파일.txt')`로 지정하고, 이미 설치된 환경에서는 `requirements=None`으로 설치를 건너뛴다.
