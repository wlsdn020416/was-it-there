// 방향별 회색 차량 실루엣. 실제 차종과 무관한 일반형 윤곽이며 촬영 구도를 맞추는 용도다.
// 좌우는 차 안에서 앞을 보는 기준이다. 좌측면을 바라보면 차의 앞이 화면 왼쪽에 온다.

export const SIDES = [
  {id: "left", ko: "좌측면", hint: "운전석 쪽 옆면 전체가 가이드를 채우도록, 차와 정면으로 마주 보고 찍어 주세요."},
  {id: "right", ko: "우측면", hint: "조수석 쪽 옆면 전체가 가이드를 채우도록, 차와 정면으로 마주 보고 찍어 주세요."},
  {id: "front", ko: "전면", hint: "앞범퍼와 양쪽 헤드라이트가 모두 들어오도록, 차 앞 중앙에서 찍어 주세요."},
  {id: "rear", ko: "후면", hint: "뒷범퍼와 양쪽 후미등이 모두 들어오도록, 차 뒤 중앙에서 찍어 주세요."},
];

const SIDE_BODY = "M18 150 L18 126 Q20 112 38 108 L96 98 L144 62 Q154 54 170 54 L270 54 Q286 54 298 64 L336 98 L374 106 Q390 110 392 126 L392 150 Q392 158 384 158 L346 158 A34 34 0 0 0 278 158 L132 158 A34 34 0 0 0 64 158 L26 158 Q18 158 18 150 Z";
const SIDE_GLASS = "M110 100 L150 68 Q156 63 166 63 L212 63 L212 100 Z M222 63 L268 63 Q280 63 290 72 L322 100 L222 100 Z";
const SIDE_LINES = "M212 100 L212 152 M150 104 L150 150";

function sideSVG(mirror) {
  const flip = mirror ? ' transform="translate(410 0) scale(-1 1)"' : "";
  return `<svg viewBox="0 0 410 200" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
  <g${flip}>
    <path d="${SIDE_BODY}" class="g-body"/>
    <path d="${SIDE_GLASS}" class="g-glass"/>
    <path d="${SIDE_LINES}" class="g-line"/>
    <circle cx="98" cy="160" r="26" class="g-wheel"/><circle cx="312" cy="160" r="26" class="g-wheel"/>
    <path d="M36 118 L58 116" class="g-line"/>
  </g></svg>`;
}

function endSVG(front) {
  const lights = front
    ? '<path d="M70 168 L130 164 L126 184 L74 186 Z M340 168 L280 164 L284 184 L336 186 Z" class="g-glass"/><path d="M160 190 L250 190 L246 214 L164 214 Z" class="g-line"/>'
    : '<path d="M66 160 L118 160 L114 186 L68 186 Z M344 160 L292 160 L296 186 L342 186 Z" class="g-glass"/><path d="M170 176 L240 176 L240 200 L170 200 Z" class="g-line"/>';
  return `<svg viewBox="0 0 410 280" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
    <path d="M110 70 Q118 46 140 44 L270 44 Q292 46 300 70 L320 128 L360 134 Q380 138 382 160 L382 236 Q382 246 372 246 L348 246 L348 262 Q348 270 338 270 L310 270 Q300 270 300 262 L300 246 L110 246 L110 262 Q110 270 100 270 L72 270 Q62 270 62 262 L62 246 L38 246 Q28 246 28 236 L28 160 Q30 138 50 134 L90 128 Z" class="g-body"/>
    <path d="M122 76 Q128 58 146 58 L264 58 Q282 58 288 76 L304 126 L106 126 Z" class="g-glass"/>
    <path d="M90 128 L66 112 L52 120 L60 132 Z M320 128 L344 112 L358 120 L350 132 Z" class="g-line"/>
    ${lights}
    <path d="M40 226 L370 226" class="g-line"/>
  </svg>`;
}

export function guideSVG(side) {
  if (side === "left") return sideSVG(false);
  if (side === "right") return sideSVG(true);
  if (side === "front") return endSVG(true);
  return endSVG(false);
}
