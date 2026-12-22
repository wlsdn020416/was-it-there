# Track B v0.10 · 밝기 변화 대응

## 같은 평가 사진에서 비교한 결과

[고정 모델](../../experiments/v10/model.json)과 [평가 결과](../../experiments/v10/test.json)를 저장했다. v0.9의 이전 평가 270쌍은 이번 비교에서 제외했다.

| 조건 | 정렬 성공 / 전체 | v0.9 F1 | v0.10 F1 | 미탐 변화 | 오탐 변화 |
|---|---:|---:|---:|---:|---:|
| 기본 |60/60|100%|100%|0 → 0|0 → 0|
| 밝기 0.6배 |56/60|92.3%|98.2%|4 → 1|0 → 0|
| 밝기 1.4배 |60/60|83.6%|95.1%|7 → 1|2 → 2|
| 확대 1.15배 |56/60|100%|100%|0 → 0|0 → 0|
| 화면 회전 10° |56/60|100%|100%|0 → 0|0 → 0|
| 전체 |288/300|95.3%|98.6%|11 → 2|2 → 2|

정렬 성공 기준 정밀도는 98.5%에서 98.6%, 재현율은 92.4%에서 98.6%로 바뀌었다. 원본 30장 단위로 5,000회 복원추출한 F1 차이의 95% 분위수 구간은 +1.1~+5.7%p다. 신규 선 150건 중 142건을 찾았고 2건을 놓쳤으며 6건은 정렬을 보류했다. 대조군 150건 중 6건도 보류했다.

## 학습과 검증

[v0.9](09-training.md)와 동일한 훈련 718쌍, 검증 164쌍을 썼다. 모두 자동 정렬을 통과한 사례다. 전 사진의 밝기를 후 사진에 맞추기 위해 아주 어둡거나 밝은 채널을 제외하고 후/전 비율의 중앙값을 구한다. 배율은 0.4~2 사이로 제한하고 유효 표본이 100개 미만이면 보정하지 않는다. 보정 후 SSIM 변화 맵에서 상위 5% 평균, 평균, 표준편차, 최댓값을 얻는다.

| 검증 후보 | F1 |
|---|---:|
| v0.9 고정 모델 |95.7%|
| 밝기 보정 SSIM 4개 특징 |96.4%|
| 국소 대비 보정(CLAHE) 후 SSIM 4개 특징 |91.8%|
| 밝기 보정 모델에 훈련 기본 조건의 후 사진을 감마 0.7, 1.5로 바꾼 292쌍 추가 |95.3%|
| 기존 12개 특징과 밝기 보정 4개 특징을 결합해 재학습 |97.5%|

각 새 후보의 임계값은 검증 F1으로 정했다. 가장 높은 결합 모델을 평가 전에 고정했다. 선택 모델은 감마 증강과 CLAHE 특징을 쓰지 않는다. CLI는 실험 비교를 위해 전체 특징을 계산한다.

## 데이터와 한계

[JijoJS/car-damage-new1](https://huggingface.co/datasets/JijoJS/car-damage-new1)의 [valid.zip](https://huggingface.co/datasets/JijoJS/car-damage-new1/tree/822ba322a726972cbe5be501bf15fb603d793eb3/data)을 사용했다([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). ID 순서로 이전 test.zip 및 새 평가 원본과 RGB 해시가 중복되지 않고 합성이 가능한 첫 30장을 사용했다. 이번에 제외된 사진은 없었다. [합성 방식](08-track-b.md)은 유지하고 난수 시드에 10000을 더했다.

같은 차량이나 유사한 장면이 분할 간에 남아 있을 수 있다. 일정 배율로 합성한 밝기 변화는 이번 보정 가정과 잘 맞는다. 반사광, 국소 그림자, 실제 차량의 촬영 각도와 파손에 대한 성능은 검증되지 않았다. 다음에는 실제 무변화 반복 촬영과 부분 그림자에서 오탐을 측정한다.

## 재현

[v0.9 재현 절차](09-training.md)에서 wit.vectors dev까지 실행한 환경에서 진행한다. train은 outputs/light/model.json을 만들고 test는 저장소의 고정 모델을 사용한다. 웹 앱과 기본 CLI 모델은 유지한다.

```powershell
uv run --frozen python -m wit.light_data
uv run --frozen python -m wit.light train
uv run --frozen python -m wit.light test
uv run --frozen python -m wit.classify outputs/track-b/0/before.png outputs/track-b/0/brightness1.4_scratch.png --model experiments/v10/model.json
```
