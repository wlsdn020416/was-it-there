# 실험 결과 원자료

발표 그래프(`experiments/charts/make_charts.py`)와 보고서 숫자의 근거로 남긴 결과 파일이다. 사진, 모델 가중치, AI Hub 원본은 없다.

| 폴더 | 내용 | 보고서 |
|---|---|---|
| `views/` | 시점·배경 변화, 차량 분리, 근접 사진 결과 | 12, 13 |
| `views/parts/` | 부품 분할 후보 CPU 결과 | 14 |
| `track-b/`, `light/`, `location/` | 합성 전후 데이터, 밝기 보정, 변화 위치 | 08–11 |
| `benchmark.json` | 공개 차량 사진 탐지·정렬 측정 | 07 |
| `street/` | 길거리 샘플 실행 요약 | 16 |
| `patch/` | 조각 SSIM 비교 | 17 |
| `pair-model/`, `pair-kairess/` | 전후 비교 분류기 교차검증, 외부 세트 결과 | 18, 20 |
| `kairess/` | kairess U-Net과 CarDD 탐지·속도 비교 | 19 |
| `external/` | 외부 평가 세트 정답 상자와 결과(사진은 재배포 불가라 없음) | 19–21 |
| `aihub-train/` | AI Hub 학습 바퀴별 기록(results.csv)과 설정 | 21, 22 |
| `aihub-stats/` | AI Hub 학습 라벨 손상 크기 분포(집계값만) | 21 |

AI Hub 관련 값은 과학기술정보통신부와 한국지능정보사회진흥원의 지원으로 구축된 '차량 파손 이미지' 데이터(AI Hub)에서 계산했다.
