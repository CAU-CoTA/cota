# 문서 레이아웃 검출 학습 코드

문서 페이지의 레이아웃 경계 heatmap을 예측하는 Heatmap Generator(HG)와, 그 heatmap을 결합해 쓰는 레이아웃 검출기의 학습·평가 코드다.

- [HG_Training](HG_Training/README.md): HG 학습, 평가, export.
- [Detector_Training](Detector_Training/README.md): 검출기(Faster R-CNN, Deformable DETR, Swin Faster R-CNN)의 단계별 학습과 평가.

두 폴더는 서로의 코드를 import하지 않는다. 검출기의 fusion 단계만 HG 학습 체크포인트 파일을 입력으로 받는다. 그래서 fusion을 학습하려면 HG를 먼저 학습한다.

각 폴더의 노트북을 그 폴더에서 열어 경로를 지정하고 실행한다. 데이터 형식과 설정은 각 폴더의 README에 있다.
