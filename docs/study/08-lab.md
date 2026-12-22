# 08 · 실험실에서 직접 비교하기

**목표** — 모델이 무엇에 반응했는지, 사진 조건을 하나씩 바꿔 확인한다. 모든 코드는 저장소 루트의 PowerShell에서 실행한다. [준비 명령](README.md)을 먼저 확인하자.

## 실험 A · 정렬하지 않은 한 픽셀의 비용

예상부터 적자. 선을 한 칸 옮긴 사진과 선이 없는 사진 중 어느 쪽이 원래 사진과 다르게 측정될까?

```powershell
@'
import numpy as np
from wit.ssim import change_map
from wit.compare import top_score

base = np.full((128, 128, 3), 110, dtype=np.uint8)
marked = base.copy()
marked[30:98, 63:65] = 225
shifted = np.roll(marked, 1, axis=1)
for name, image in [
    ("same", marked),
    ("shift1", shifted),
    ("aligned", np.roll(shifted, -1, axis=1)),
    ("removed", base),
]:
    print(name, round(top_score(change_map(marked, image)), 5))
'@ | uv run --frozen python -
```

여기서 `np.roll`은 바깥으로 밀린 열을 반대편으로 보낸다. 가장자리의 색이 모두 같은 합성 자료에서만 편리하다. 실제 차량 사진에 그대로 적용하면 가짜 경계가 생길 수 있다.

## 실험 B · 세 방법에 똑같은 입력 주기

처음 실행할 때 모델 가중치를 내려받는다. 재실행 시 캐시를 활용한다. 사진을 새로 찍지 않아도 된다.

```powershell
@'
import numpy as np
from wit.compare import demo, top_score
from wit.features import extract
from wit.patch import change_maps
from wit.ssim import change_map

a, b, _ = demo()
bright = np.clip(a.astype(np.int16) + 20, 0, 255).astype(np.uint8)
for name, image in [("same", a), ("bright", bright), ("line", b)]:
    s = change_map(a, image)
    d, p = change_maps(*extract(a, image))
    assert s.shape == (518, 518)
    assert d.shape == p.shape == (37, 37)
    assert np.all(p <= d + 1e-6)
    print(name, [round(top_score(m), 6) for m in (s, d, p)])
'@ | uv run --frozen python -
```

숫자는 SSIM 차이, 동일 위치 특징 거리, 최근접 특징 거리 순이다. `uint8`에서 곧바로 덧셈하면 범위를 넘는 값이 돌아갈 수 있으므로 정수 폭을 먼저 넓힌다. 다른 환경에서는 마지막 몇 자리가 달라질 수 있다.

## 실험 C · 그림과 원시 수치 지도 대조하기

```powershell
uv run --frozen python -m wit.compare --demo --out outputs/study
$run = Get-ChildItem outputs/study -Directory -Filter "wit-*" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Get-Content (Join-Path $run.FullName "metrics.json") -Encoding utf8
@'
import sys
import numpy as np
from pathlib import Path
with np.load(Path(sys.argv[1]) / "maps.npz") as maps:
    for name in maps.files:
        m = maps[name]
        row, col = np.unravel_index(m.argmax(), m.shape)
        print(name, m.shape, "peak xy", round((col+.5)/m.shape[1], 3),
              round((row+.5)/m.shape[0], 3))
'@ | uv run --frozen python - $run.FullName
```

출력된 폴더의 `report.html`을 연다. 밝은 선은 왼쪽 아래에서 오른쪽 위 방향으로 뻗는다. 최댓값의 좌표가 선 가까이에 있는지 확인하자. 37칸 지도와 518칸 지도를 같은 0~1 좌표계로 비교하려고 열과 행에 0.5를 더해 셀 중심을 사용했다. NumPy의 `[행, 열]`을 화면의 `(x, y)`로 옮길 때 순서를 바꾸는 것도 중요하다.

## 관찰 기록지

| 조건 | 실행 전 예상 | SSIM | 동일 위치 | 최근접 | 위치나 해석에서 주의할 점 |
|---|---|---:|---:|---:|---|
| 동일 사진 | | | | | |
| 전체 밝기 +20 | | | | | |
| 새 선 | | | | | |

<details><summary>실행 후 펼치기 · 해석 기준</summary>

**Windows CPU에서 v0.3으로 실행한 참고값**이다. 합성 입력만 사용했다. 실험 A에서 동일 사진은 0, 한 칸 이동은 0.54357, 정렬 복구는 0, 선 제거는 0.70138이었다. 자국이 그대로 있어도 위치를 한 칸 옮기는 것만으로 큰 변화가 나타났다.

| 실험 B의 조건 | SSIM 차이 | 동일 위치 특징 거리 | 최근접 특징 거리 |
|---|---:|---:|---:|
| 동일 사진 | 0.000000 | 0.000000 | 0.000000 |
| 전체 밝기 +20 | 0.031178 | 0.001167 | 0.001167 |
| 새 선 | 0.365724 | 0.538757 | 0.482389 |

실험 C에서 SSIM의 최고점은 약 (0.217, 0.549), 두 특징 지도의 최고점은 모두 (0.473, 0.473)이었다. 같은 선에서도 SSIM은 왼쪽 부분, 특징 비교는 가운데 꺾인 부분 근처를 강조했다. 지도별 해상도가 다르므로 소수점 단위 좌표 차이를 위치 정확도로 해석하지 않는다.

- A에서 같은 사진과 정렬 복구는 0에 가깝다. 위치 이동만 해도 차이가 남는다. 이 실험은 실제 손상과 촬영 위치가 섞일 수 있음을 보여준다.
- B에서 동일 사진은 셋 다 0에 가깝다. 밝기만 바뀌었을 때의 반응은 각 방법 안에서 새 선의 반응과 비교한다. 한 번의 비교로 일반화하지 않는다.
- C에서 가장 강한 한 지점과 상위 5% 평균은 다른 요약이다. 최댓값 한 곳이 선을 벗어나면 원본과 정렬을 확인하고 주변 분포도 살펴본다.

</details>

## 다음에 실제 문을 찍는다면

[첫 촬영 계획](../archive/02-pilot-v0.1.md)의 정면 8장부터 시작한다. 사진 순서가 섞이면 기록 파일의 해시부터 점검한다. 선택 범위를 바꿔가며 가장 높은 점수만 남기지 말고 사각형을 먼저 정한 뒤 세 방법에 공유한다. 실제 차체에 자국을 만들지 않는다.

### 마지막 세 문장

1. 자동 정렬의 RMSE가 작아도 잘못된 비교가 가능한 이유는 ______이다.
2. 같은 위치 거리보다 최근접 거리가 작거나 같은 이유는 ______이다.
3. 변화가 강해도 새 파손이라고 단정할 수 없는 이유는 ______이다.

각 문장에 실제 사진 한 장면을 예로 들 수 있다면, 이번 버전이 해결하는 문제와 남아 있는 문제를 구분할 수 있다.

---

[목차](README.md) · [이전](07-evaluation.md)
