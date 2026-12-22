// A single, local snapshot of the four-side inspection.
const WIDTH = 1080;
const MARGIN = 54;
const CONTENT = WIDTH - 2 * MARGIN;
const PHOTO = (CONTENT - 20) / 2;
const INK = "#102941";
const MUTED = "#49627d";
const BLUE = "#075dc2";
const AMBER = "#915000";
const SIDES = {left: "좌측면", right: "우측면", front: "전면", rear: "후면"};

function font(size, weight = 400) {
  return `${weight} ${size}px system-ui, "Apple SD Gothic Neo", "Malgun Gothic", sans-serif`;
}

function text(ctx, value, x, y, size, color = INK, weight = 400) {
  ctx.font = font(size, weight);
  ctx.fillStyle = color;
  ctx.textBaseline = "top";
  ctx.fillText(value, x, y);
}

function wrap(ctx, value, width, size) {
  ctx.font = font(size);
  const lines = [];
  for (const paragraph of value.split(/\r?\n/)) {
    let line = "";
    for (const char of paragraph) {
      if (line && ctx.measureText(line + char).width > width) {
        lines.push(line);
        line = "";
      }
      line += char;
    }
    lines.push(line);
  }
  return lines;
}

function corners([x0, y0, x1, y1]) {
  return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
}

function regions(side, target) {
  const {width, height} = side.after;
  const short = Math.min(width, height);
  const box = target.candidate?.after.bbox;
  const [x, y] = box ? [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2] : target.point;
  const extent = box ? Math.max((box[2] - box[0]) * width, (box[3] - box[1]) * height)
    : short * 0.06;
  const radius = Math.max(extent * 3, short * 0.08) / 2;
  const after = [x - radius / width, y - radius / height, x + radius / width, y + radius / height];
  const matrix = side.analysis?.alignment?.after_to_before;
  if (side.analysis?.status !== "ok" || !matrix) return {after};
  const points = corners(after).map(([u, v]) => matrix.map(([a, b, c]) => a * u + b * v + c));
  const xs = points.map(p => p[0]);
  const ys = points.map(p => p[1]);
  return {after, before: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]};
}

function crop(ctx, photo, region, x, y) {
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(x, y, PHOTO, PHOTO, 18);
  ctx.clip();
  ctx.fillStyle = "#eaf0f6";
  ctx.fillRect(x, y, PHOTO, PHOTO);
  if (!photo || !region) {
    text(ctx, photo ? "위치 비교 보류" : "사진 없음", x + 32, y + PHOTO / 2 - 18, 34, MUTED);
  } else {
    const [x0, y0, x1, y1] = region;
    ctx.strokeStyle = "#bacadd";
    ctx.lineWidth = 4;
    ctx.beginPath();
    for (let offset = 0; offset < 2 * PHOTO; offset += 24) {
      ctx.moveTo(x + offset, y);
      ctx.lineTo(x + offset - PHOTO, y + PHOTO);
    }
    ctx.stroke();
    const w = PHOTO / (x1 - x0);
    const h = PHOTO / (y1 - y0);
    ctx.drawImage(photo.bitmap, x - x0 * w, y - y0 * h, w, h);
  }
  ctx.restore();
}

function statusOf(side) {
  const {analysis, before, after} = side;
  if (analysis?.status === "ok") return ["완료", BLUE];
  if (analysis?.status === "held") return ["보류", AMBER];
  if (analysis?.status === "error") return ["분석 오류", AMBER];
  if (before && after) return ["분석 대기", MUTED];
  return ["미촬영", MUTED];
}

// Measure each block once so notes of any length also fit in the PNG.
function layout({record, sides, labels}) {
  const measure = document.createElement("canvas").getContext("2d");
  const blocks = [];
  let height = 0;
  function add(size, paint) {
    blocks.push({top: height, size, paint});
    height += size;
  }
  function paragraph(value, color = MUTED) {
    const lines = wrap(measure, value, CONTENT - 12, 31);
    add(lines.length * 46 + 12, (ctx, y) => {
      lines.forEach((line, i) => text(ctx, line, MARGIN, y + i * 46, 31, color));
    });
  }
  const entries = Object.entries(SIDES).map(([id, ko]) => {
    const side = sides[id] || {};
    return {name: side.meta?.ko || ko, side, saved: record.sides[id]};
  });
  const date = new Date(record.created_at).toLocaleString("ko-KR", {
    dateStyle: "long", timeStyle: "short"
  });
  add(212, (ctx, y) => {
    ctx.fillStyle = INK;
    ctx.fillRect(0, y, WIDTH, 192);
    text(ctx, "Was It There? 점검 리포트", MARGIN, y + 41, 58, "#fff", 750);
    text(ctx, "작성  " + date, MARGIN, y + 122, 30, "#cae4ff");
  });
  for (const {name, side} of entries) {
    const [status, color] = statusOf(side);
    const targets = side.targets || [];
    const reviewed = targets.filter(t => side.reviews?.[t.id]?.decision).length;
    const missing = !side.before ? "대여 전" : "반납 후";
    const detail = !side.before && !side.after ? "사진 없음"
      : !side.before || !side.after ? missing + " 사진 필요"
      : targets.length ? `위치 ${targets.length}곳   ·   확인 ${reviewed}곳`
      : side.analysis?.status === "ok" ? "표시된 후보 없음" : "";
    const existing = side.analysis?.status === "ok" ? side.analysis.existing_candidates?.length || 0 : 0;
    const detailText = existing ? `${detail}${detail ? "   ·   " : ""}기존 ${existing}곳 제외` : detail;
    add(83, (ctx, y) => {
      ctx.fillStyle = "#e1e9f1";
      ctx.fillRect(MARGIN, y, CONTENT, 2);
      text(ctx, name, MARGIN, y + 21, 35, INK, 700);
      text(ctx, status, 245, y + 22, 33, color, 700);
      text(ctx, detailText, 520, y + 23, 31, MUTED);
    });
    for (const hold of side.analysis?.hold_reasons || []) paragraph(hold.message, AMBER);
  }
  for (const {name, side} of entries) {
    for (const target of side.targets || []) {
      const c = target.candidate;
      const review = side.reviews?.[target.id];
      const title = c ? `후보 ${target.number}  ·  ${c.label_ko || labels.damage[c.label] || c.label}`
        : `직접 지정 U${target.number}`;
      const region = side.after ? regions(side, target) : {};
      add(PHOTO + 174, (ctx, y) => {
        ctx.fillStyle = "#edf5ff";
        ctx.fillRect(0, y + 12, WIDTH, 78);
        text(ctx, name + "    /    " + title, MARGIN, y + 30, 35, BLUE, 700);
        const right = MARGIN + PHOTO + 20;
        text(ctx, "대여 전", MARGIN, y + 106, 30, MUTED, 600);
        text(ctx, "반납 후", right, y + 106, 30, MUTED, 600);
        crop(ctx, side.before, region.before, MARGIN, y + 151);
        crop(ctx, side.after, region.after, right, y + 151);
      });
      if (Object.values(region).some(box => box.some(v => v < 0 || v > 1))) {
        paragraph("빗금은 사진 범위 밖입니다.", AMBER);
      }
      const decision = labels.decisions[review?.decision] || "확인 안 함";
      const reason = labels.reasons[review?.reason];
      paragraph("판단   " + decision + (reason ? "  ·  " + reason : ""), INK);
      if (review?.note) paragraph("메모   " + review.note);
    }
  }
  add(412, (ctx, y) => {
    ctx.fillStyle = "#f0f5fa";
    ctx.fillRect(0, y + 22, WIDTH, 390);
    text(ctx, "SHA-256 앞 12자리", MARGIN, y + 54, 30, INK, 700);
    text(ctx, "대여 전", 462, y + 54, 28, MUTED);
    text(ctx, "반납 후", 772, y + 54, 28, MUTED);
    entries.forEach(({name, saved}, i) => {
      const top = y + 112 + i * 48;
      text(ctx, name, MARGIN, top, 28);
      text(ctx, saved?.before_sha256?.slice(0, 12) || "—", 462, top, 28);
      text(ctx, saved?.after_sha256?.slice(0, 12) || "—", 772, top, 28);
    });
    text(ctx, "점수는 확률이 아니며 판단은 사용자가 했습니다", MARGIN, y + 336, 31, INK, 600);
  });
  return {blocks, height};
}

function paintStrip(canvas, blocks, top, height) {
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("리포트 이미지를 만들 수 없어요.");
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, WIDTH, height);
  for (const block of blocks) {
    if (block.top < top + height && block.top + block.size > top) {
      block.paint(ctx, block.top - top);
    }
  }
}

function uint32(value) {
  const bytes = new Uint8Array(4);
  new DataView(bytes.buffer).setUint32(0, value);
  return bytes;
}

function pngChunk(name, bytes) {
  const type = new TextEncoder().encode(name);
  let crc = 0xffffffff;
  for (const part of [type, bytes]) {
    for (const byte of part) {
      crc ^= byte;
      for (let bit = 0; bit < 8; bit++) {
        crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
      }
    }
  }
  return new Blob([uint32(bytes.length), type, bytes, uint32(~crc)]);
}

// Long reports can exceed mobile canvas limits. Encode 1024 rows at a
// time into a single PNG stream instead of allocating the entire bitmap.
async function tallPNG(canvas, blocks, height) {
  const stream = new CompressionStream("deflate");
  const compressed = new Response(stream.readable).arrayBuffer();
  const writer = stream.writable.getWriter();
  const stride = WIDTH * 4;
  for (let top = 0; top < height; top += 1024) {
    const rows = Math.min(1024, height - top);
    paintStrip(canvas, blocks, top, rows);
    const pixels = canvas.getContext("2d").getImageData(0, 0, WIDTH, rows).data;
    // RGBA scanlines with a zero filter byte preceding each row.
    const lines = new Uint8Array(rows * (stride + 1));
    for (let i = 0; i < rows; i++) {
      lines.set(pixels.subarray(i * stride, (i + 1) * stride), i * (stride + 1) + 1);
    }
    await writer.write(lines);
  }
  await writer.close();
  const header = new Uint8Array([...uint32(WIDTH), ...uint32(height), 8, 6, 0, 0, 0]);
  return new Blob([
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", header),
    pngChunk("IDAT", new Uint8Array(await compressed)),
    pngChunk("IEND", new Uint8Array())
  ], {type: "image/png"});
}

export async function buildReportPNG(input) {
  const {blocks, height} = layout(input);
  const canvas = document.createElement("canvas");
  canvas.width = WIDTH;
  if (height > 12000 && typeof CompressionStream !== "undefined") {
    return tallPNG(canvas, blocks, height);
  }
  paintStrip(canvas, blocks, 0, height);
  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error("리포트 저장에 실패했어요.")), "image/png");
  });
}
