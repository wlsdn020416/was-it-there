# v0.14 · 차량 부품 분할 후보 평가

[사진별 결과와 실행 설정](../../experiments/v14/cpu.json) · [근접 사진 구성](13-closeups.md)

## 목적

대여 전후 사진을 같은 부품끼리 묶어 보여줄 때 Majorburn 모델이 내놓는 부품 이름을 얼마나 일관되게 사용할 수 있는지 살핀다. 같은 차량에서 시점별 이름과 개수를 비교하고, 차량 일부만 보이는 사진에서 검출이 빠지는 경우를 기록한다.

## 모델

| 항목 | 확인한 내용 |
|---|---|
| 모델 | [Majorburn/yolov11-carparts-seg](https://huggingface.co/Majorburn/yolov11-carparts-seg/tree/cff8060ca063b38dc03aa9aac596f1795e0e2db5) |
| 리비전 | `cff8060ca063b38dc03aa9aac596f1795e0e2db5` |
| 카드의 라이선스 표기 | AGPL-3.0 |
| 카드의 클래스 | 23개. 예시는 back_bumper, front_bumper, hood, doors, lights, mirrors, wheels. 카드에서 전체 목록은 확인 안 됨 |
| 작성자 보고 성능 | mAP50 71.0%. 박스·마스크 중 어느 지표인지, 평가 데이터와 클래스별 점수는 확인 안 됨 |
| 가중치 | 카드에서 형식은 확인 안 됨. 저장소 파일은 PyTorch `best.pt`(6,016,100바이트). SHA-256을 대조한 뒤 로드 |

가중치에서 읽은 클래스는 ID 0부터 다음 순서다.

```text
back_bumper, back_door, back_glass, back_left_door, back_left_light,
back_light, back_right_door, back_right_light, front_bumper, front_door,
front_glass, front_left_door, front_left_light, front_light,
front_right_door, front_right_light, hood, left_mirror, object,
right_mirror, tailgate, trunk, wheel
```

## 실행

저장소 루트에서 실행한다. 실험용 패키지는 uv의 임시 환경에서 불러온다.

```powershell
uv run --frozen --with ultralytics==8.4.252 --with torchvision==0.29.2 python -m wit.parts
```

`outputs/views/parts/cpu/`에 사진별 마스크 미리보기, 조건별 모음 이미지와 `results.json`을 저장한다. 파일명은 `차량ID-조건.jpg`이고 모음 이미지는 `조건.jpg`다. PyTorch에서 CUDA가 사용 가능하면 같은 절차를 GPU에서도 실행해 `cuda/`에 따로 저장한다.

## 자료와 측정 방법

[v0.12 Carvana 12대](12-views.md)의 원본 04·05·06번 36장과 05번에서 만든 [근접 크롭](13-closeups.md) 48장을 사용했다. 크롭 위치는 정답 차량 마스크의 경계 상자로 정했다. 모델에는 각 사진의 RGB 영상만 전달했다.

입력 크기 설정 640, 신뢰도 하한 0.25, NMS IoU 0.7로 한 장씩 처리했다. 차량 한 대의 04번 사진으로 한 번 예열한 뒤 예측 호출부터 결과를 CPU로 가져올 때까지 경과 시간을 쟀다. 파일 읽기, 모델 준비와 미리보기 저장은 제외했다. CPU는 Intel Core i7-3770, PyTorch 2.16.0+cpu에서 스레드를 4개로 설정했다. 이 PC의 GeForce GT 620에서는 CUDA를 사용할 수 없어 GPU 시간은 확인 안 됨.

## 결과

각 조건은 12장이다. 마스크 수에는 같은 라벨의 여러 검출도 포함했다. [CPU 결과](../../experiments/v14/cpu.json)의 summary에는 조건별 부품 이름과 개수, rows에는 사진별 이름과 개수, 시간(ms)이 있다.

| 조건 | 미검출 사진 | 마스크 합계 | 장당 CPU 중앙값 |
|---|---:|---:|---:|
| view04 | 0 | 120 | 4.57초 |
| view05 | 0 | 105 | 4.63초 |
| view06 | 0 | 88 | 4.60초 |
| doors | 0 | 70 | 4.33초 |
| door_tight | 9 | 3 | 4.65초 |
| front_bumper | 2 | 24 | 5.69초 |
| rear_bumper | 0 | 42 | 6.11초 |

### 1. 시점별 라벨 일관성

세 시점에 모두 같은 이름이 한 번 이상 나온 차량은 front_left_door 10대, back_left_door 9대, back_bumper 6대, front_bumper 0대였다. 한쪽 측면을 담은 05번에서도 8대가 front_left_door와 front_right_door를 동시에 출력했다. 이름이 같아도 두 마스크가 실제로 같은 문을 가리키는지는 추가 확인이 필요하다.

### 2. 부분 사진

문 안쪽 12장에서 문 라벨은 0건이었다. 나머지 검출은 tailgate 2건과 wheel 1건이다. 앞범퍼 주변에서 front_bumper가 나온 사진은 3장(4개), 뒤범퍼 주변에서 back_bumper가 나온 사진은 7장(8개)이었다.

### 3. 흰 차량 0ce66b539f52

04·05·06번에 각각 13·11·9개가 검출됐다. 05번 미리보기에서 앞뒤 문과 범퍼 영역이 보이지만 좌우 앞문과 좌우 뒷문 이름이 모두 나왔다. 문 주변은 front_right_door와 back_right_door 각 1개, wheel 3개, trunk 1개였다. 문 안쪽은 검출이 없고 앞범퍼 주변은 hood 1개였다. 뒤범퍼 주변은 back_bumper, trunk, wheel, back_right_light 각 1개였다.

## 채택 판단과 한계

**부품 이름만으로 전후 사진을 자동 연결하는 용도는 보류한다.** 전체 차량 사진에서 사람이 부품 후보를 고르고 수정하는 시연에 한해 조건부로 채택할 수 있다. 근접 사진은 사용자가 부품을 직접 지정할 경로가 필요하다.

부품별 정답이 없어 정확도와 마스크 IoU는 확인 안 됨. 스튜디오 12대의 반복 관측이며 크롭은 실제 재촬영에 따른 원근·조명 변화를 반영하지 않는다. 다이캐스트 모형과 실외 차량에서의 검출, 서버 처리 시간도 별도 검증 대상이다.
