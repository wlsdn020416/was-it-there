"""Create an offline comparison sheet; photos stay outside git."""
import json

from .views import ROOT, cases

LABELS = {"identity": "같은 사진", "background": "배경 교체",
          "background_masked": "동일 시점 · 배경 제거", "view": "시점 변경",
          "both": "시점과 배경 변경", "view_masked": "다른 시점 · 배경 제거"}


def main():
    rows = json.loads((ROOT/"rows.json").read_text())
    variants = {name: (base, typ) for name, base, typ, _ in cases()}
    cards = []
    for row in rows:
        name = row["condition"]
        base, typ = variants[name]
        key, v = row["vehicle"], row["view"]
        state = row["decision"]
        status = {"control": "변화 미감지", "change": "변화 경보", "deferred": "정렬 보류"}[state]
        overlap = "" if row["iou"] is None else f' · 윤곽 IoU {row["iou"]:.3f}'
        cards.append(f"""<article class="{state}"><small>{key} · 05 → 0{v}</small>
        <h2>{LABELS[name]}</h2><div><img loading="lazy" alt="전" src="{key}/5-{base}.png">
        <img loading="lazy" alt="후" src="{key}/{v}-{typ}.png"></div>
        <strong>{status}</strong>{overlap}</article>""")
    html = """<!doctype html><html lang="ko"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Was It There? · 시점과 배경</title>
    <style>
    body{margin:4%;background:#f5f6f1;color:#183c37;font:16px/1.6 system-ui}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:16px}
    article{background:white;padding:16px;border-radius:12px}h2{font-size:18px;margin:4px 0}
    div{display:flex;gap:2%}img{width:49%;margin:8px 0}.change strong{color:#b33519}
    select{padding:8px;font:inherit;margin:0 0 16px}.deferred strong{color:#845e05}
    small{letter-spacing:.08em}</style>
    <small>WAS IT THERE? / 0.12</small><h1>시점과 배경에 따른 변화 경보</h1>
    <p>왼쪽은 기준 사진, 오른쪽은 비교 사진입니다. 윤곽 IoU는 차량 실루엣의 겹침 정도입니다.
    같은 부품의 위치 일치나 손상 발생을 보장하지 않습니다.</p>
    <select aria-label="판정별 보기" onchange="for(const a of document.querySelectorAll('article'))
    a.hidden=!!this.value &amp;&amp; a.className!==this.value">
    <option value="">전체</option><option value="change">변화 경보</option>
    <option value="deferred">정렬 보류</option><option value="control">변화 미감지</option>
    </select><main>""" + "".join(cards) + "</main></html>"
    (ROOT/"index.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    main()
