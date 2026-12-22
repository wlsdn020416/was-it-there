# 서버 API와 결과 JSON 형식 (v1)

**2026-12-22 · 1단계** · 웹앱(`web/`)과 분석 서버(`server/`)가 이 문서를 기준으로 따로 개발한다. 형식을 바꿀 때는 이 문서부터 고치고 `version`을 올린다.

## 원칙

- 한 요청에 한 방향을 처리한다. 출발 전 등록 점검은 사진 한 장, 반납 비교는 전후 한 쌍을 보낸다.
- 서버는 사진을 **저장하지 않는다.** 응답에는 사진이나 크롭 이미지를 넣지 않고 좌표만 넣는다. 확대 화면은 웹앱이 자기가 가진 원본에서 잘라 그린다.
- **좌표는 모두 정규화 좌표**다. EXIF 방향을 바로잡은 사진의 왼쪽 위가 (0, 0), 오른쪽 아래가 (1, 1)이다. 서버는 `ImageOps.exif_transpose`, 웹앱은 `createImageBitmap(file, {imageOrientation: "from-image"})`로 같은 방향을 맞춘다.
- 점수는 손상 확률이 아니다. 화면에 "확률"로 표시하지 않는다.

## 엔드포인트

### `GET /api/v1/health`

```json
{"ok": true, "version": "1", "device": "cuda", "models_loaded": true, "gpu_memory_mb": 2140}
```

`gpu_memory_mb`는 CUDA일 때 서버가 지금까지 가장 많이 쓴 GPU 메모리(`torch.cuda.max_memory_allocated`)다. CPU면 `null`. 공용 GPU 사용량을 확인하는 용도다. 위 숫자는 형식 예시이며 측정값이 아니다.

### `POST /api/v1/check`

출발 전 사진을 등록할 때 `multipart/form-data`로 `side`(front, rear, left, right)와 `photo`(JPEG·PNG 한 장, 20 MiB 이하)를 보낸다. 차량 분리만 실행하며 서버에 사진을 저장하지 않는다.

```json
{
  "version": "1", "request_id": "b6f1c2", "side": "left",
  "status": "ok", "hold_reasons": [],
  "image": {"width": 1600, "height": 1200},
  "vehicle": {"found": true, "bbox": [0.1, 0.25, 0.9, 0.75], "area": 0.31, "ratio": 2.1333333333333333},
  "timing_ms": {"vehicle": 82, "total": 100}
}
```

HTTP 200에서 기준을 통과하면 `ok`, 다음 순서로 처음 해당하는 사유가 있으면 `held`와 사유 한 건을 반환한다.

| 코드 | 조건 |
|---|---|
| `vehicle_missing` | 차량 미검출. bbox와 ratio는 null, area는 0 |
| `vehicle_too_small` | 차량 마스크 면적이 사진의 10% 미만 |
| `orientation_mismatch` | 좌·우측면에서 ratio가 1.7 미만이거나 전·후면에서 1.7 이상 |

ratio는 EXIF 보정 후 차량 경계 상자의 픽셀 너비를 픽셀 높이로 나눈 값이다. 측면과 전후면의 구도 차이를 확인하는 휴리스틱이며 좌우 또는 앞뒤를 개별 식별하지 않는다. 기준은 `server/analysis.py`의 `SIDE_RATIO_THRESHOLD`에서 관리한다. 시간 단위는 밀리초다. 잘못된 요청은 HTTP 400 `image_unreadable`, 처리 실패는 HTTP 503 `server_busy`로 아래 공통 오류 형식을 따른다.

### `POST /api/v1/compare`

`multipart/form-data`

| 필드 | 값 |
|---|---|
| `side` | `front` · `rear` · `left` · `right` (좌우는 차 안에서 앞을 보는 기준) |
| `before` | 대여 전 사진 파일 (JPEG·PNG, 20MB 이하) |
| `after` | 반납 후 사진 파일 |

웹앱은 업로드 전에 긴 변을 2,048px 이하로 줄여 보낸다. 정규화 좌표라 축소해도 결과를 그대로 쓸 수 있다.

## 응답

```json
{
  "version": "1",
  "request_id": "b6f1c2",
  "side": "left",
  "status": "ok",
  "hold_reasons": [],
  "images": {
    "before": {"width": 2048, "height": 1365, "sha256": "…"},
    "after":  {"width": 2048, "height": 1365, "sha256": "…"}
  },
  "vehicle": {
    "before": {"found": true, "bbox": [0.08, 0.31, 0.93, 0.80], "area": 0.29},
    "after":  {"found": true, "bbox": [0.10, 0.30, 0.94, 0.79], "area": 0.28}
  },
  "alignment": {
    "method": "mask_similarity",
    "after_to_before": [[1.012, 0.0, -0.021], [0.0, 1.012, 0.004]],
    "silhouette_iou": 0.95,
    "gate": 0.9,
    "passed": true
  },
  "candidates": [
    {
      "id": "c1",
      "label": "scratch",
      "label_ko": "긁힘",
      "score": 0.62,
      "after":  {"bbox": [0.41, 0.58, 0.47, 0.61], "polygon": [[0.41, 0.59], [0.47, 0.58], [0.47, 0.61], [0.41, 0.61]]},
      "before": {"bbox": [0.40, 0.58, 0.46, 0.61], "inside": true}
    }
  ],
  "existing_candidates": [
    {
      "id": "e1", "label": "scratch", "label_ko": "긁힘", "score": 0.68,
      "after": {"bbox": [0.5, 0.4, 0.6, 0.5], "polygon": [[0.5, 0.4], [0.6, 0.4], [0.6, 0.5], [0.5, 0.5]]},
      "before": {"bbox": [0.485, 0.4088, 0.5862, 0.51], "inside": true},
      "matched_before": {"bbox": [0.485, 0.4088, 0.5862, 0.51], "label": "dent", "label_ko": "찌그러짐", "score": 0.54, "iou": 1.0}
    }
  ],
  "before_candidate_count": 1,
  "models": {
    "vehicle": {"name": "facebook/mask2former-swin-tiny-coco-instance", "revision": "22c4a2f…"},
    "damage":  {"name": "sosa123454321/cekicin-cardd-yolov8s-seg-onnx", "revision": "e1d63c4…"}
  },
  "timing_ms": {"vehicle": 210, "damage_before": 44, "damage": 45, "total": 340}
}
```

### 필드 설명

| 필드 | 설명 |
|---|---|
| `status` | `ok`: 비교 가능. `held`: 비교 보류(`hold_reasons`에 사유). `error`: 처리 실패 |
| `hold_reasons` | `[{"code": "…", "message": "…"}]`. 아래 코드표 참고. `message`는 화면에 그대로 보여줄 한국어 문장 |
| `vehicle.*.bbox` | 차량 마스크의 경계 상자 `[x0, y0, x1, y1]` |
| `vehicle.*.area` | 사진에서 차량이 차지하는 비율 |
| `alignment.after_to_before` | 반납 사진의 정규화 좌표 `(x, y)`를 대여 전 사진 좌표로 옮기는 2×3 행렬. `x' = a·x + b·y + c`, `y' = d·x + e·y + f`. 이동·배율(필요하면 작은 회전)만 쓴다. 이용자가 직접 누른 위치도 웹앱이 이 행렬로 옮긴다 |
| `alignment.silhouette_iou` | 행렬로 옮긴 반납 차량 마스크와 대여 전 차량 마스크의 IoU |
| `alignment.passed` | `silhouette_iou ≥ gate`. `false`면 `status`는 `held` |
| `candidates` | 출발 전 후보와 대응되지 않은 반납 후보(c1, c2, …). 보류 시 대조를 건너뛰므로 반납 후보를 그대로 담고 각 `before`는 `null`이다. |
| `existing_candidates` | 출발 전에도 같은 위치에서 후보가 검출된 반납 후보(e1, e2, …). 기존 후보 구조에 `matched_before`를 추가한다. 정렬 보류 시 빈 배열이다. |
| `existing_candidates[].matched_before` | 출발 전 실제 검출 상자 `bbox`와 `label`, `label_ko`, `score`, 반납 후보를 옮긴 상자와의 `iou`. 두 상자 모두 출발 전 사진의 정규화 좌표를 사용한다. |
| `before_candidate_count` | 출발 전 후보 중 차량 마스크와 50% 이상 겹치는 후보 수. 출발 전 차량 미검출 시 0이다. |
| `timing_ms.damage_before` | 출발 전 손상 후보 추출·필터 시간(ms). `damage`는 반납 후보 처리와 대조 시간이다. |
| `dropped_outside_vehicle` | 손상 후보 중 반납 사진 차량 마스크와 겹치는 비율이 0.5 미만이라 뺀 개수. 이 기준은 2026-12-22 길거리 사진을 보기 전에 정했다 |
| `candidates[].label` | `dent` 찌그러짐 · `scratch` 긁힘 · `crack` 균열 · `glass_shatter` 유리 파손 · `lamp_broken` 램프 파손 · `tire_flat` 타이어 공기압 저하 의심 |
| `candidates[].after.polygon` | 후보 마스크의 단순화 다각형(꼭짓점 64개 이하) |
| `candidates[].before.inside` | 옮긴 위치가 대여 전 사진 안에 완전히 들어오는지. `false`면 그 후보는 "범위 밖"으로 보류 |

### 기존 후보 대조

정렬을 통과한 경우에만 반납 후보의 `before.bbox`를 출발 전 후보 상자와 비교한다. IoU가 0.2 이상이거나 옮긴 상자의 중심이 출발 전 상자 안(경계 포함)에 있으면 기존 후보로 분류한다. 라벨이 달라도 대조하며, 여러 후보가 일치하면 IoU가 가장 높은 후보를 선택한다. 동률이면 먼저 검출된 후보를 사용한다.

두 목록은 사진에서 검출된 위치의 일치 여부를 나타낸다. 출발 전 후보가 없더라도 실제 손상의 발생 시점은 이용자가 사진을 보고 확인해야 한다.

### 보류·오류 코드

| code | 상황 | 화면 문구 예 |
|---|---|---|
| `vehicle_missing_before` | 대여 전 사진에서 차량을 못 찾음 | 대여 전 사진에서 차를 찾지 못했어요. 차 한 면 전체가 나온 사진을 골라 주세요 |
| `vehicle_missing_after` | 반납 사진에서 차량을 못 찾음 | 반납 사진에서 차를 찾지 못했어요. 가이드에 맞춰 다시 찍어 주세요 |
| `silhouette_mismatch` | 차량 윤곽 IoU가 기준 미만 | 두 사진의 구도가 달라요. 가이드에 맞춰 다시 찍어 주세요 |
| `vehicle_too_small` | 차량 면적 비율이 0.1 미만 | 차가 너무 작게 나왔어요. 조금 더 가까이에서 찍어 주세요 |
| `image_unreadable` (error) | 사진을 열 수 없음 | 사진을 열 수 없어요. 다른 사진을 골라 주세요 |
| `server_busy` (error) | GPU 메모리 부족 등 | 서버가 바빠요. 잠시 후 다시 시도하거나 오프라인 시연을 써 주세요 |

오류 응답은 HTTP 4xx·5xx와 함께 `{"version": "1", "status": "error", "hold_reasons": [{"code": "…", "message": "…"}]}`를 보낸다.

## 웹앱이 저장하는 기록

차량 한 대의 기록은 웹앱이 만든다. 서버 응답을 면별로 담고 이용자의 확인을 별도 필드에 둔다.

```json
{
  "record_version": "1",
  "created_at": "2026-12-23T14:05:00+09:00",
  "sides": {
    "left": {
      "before_sha256": "…", "after_sha256": "…",
      "analysis": { "…서버 응답 전체…": "" },
      "reviews": [
        {"target": "c1", "decision": "seen_before", "note": ""},
        {"target": {"after_point": [0.62, 0.55]}, "decision": "hard_to_compare", "reason": "reflection"}
      ]
    },
    "front": null, "rear": null, "right": null
  }
}
```

| decision | 화면 문구 |
|---|---|
| `seen_before` | 이전에도 비슷한 흔적이 보여요 |
| `not_seen_before` | 이전 사진에서는 확인되지 않아요 |
| `hard_to_compare` | 비교하기 어려워요 (`reason`: `reflection` 반사, `occlusion` 가림, `blur` 흐림, `out_of_frame` 범위 밖, `other`) |

## 오프라인 시연 데이터

`web/demo/<세트>/<side>.json`에 위 응답 형식 그대로 저장하고, 같은 폴더에 공유해도 되는 사진(공개 데이터 또는 번호판·얼굴을 가린 사진)을 둔다. 웹앱은 서버가 응답하지 않으면 이 데이터로 같은 화면을 재생한다.
