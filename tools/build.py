"""Gộp content/*.md và catalog/* thành site/data.js. Chỉ dùng thư viện chuẩn.  Chạy: python tools/build.py"""
import datetime, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf8")


def parse(f):
    head, body = re.match(r"---\n(.*?)\n---\n(.*)", f.read_text("utf8"), re.S).groups()
    return dict(line.split(": ", 1) for line in head.splitlines() if ": " in line), body.strip() + "\n"


def lessons():
    """content/vi giữ phần đầu đầy đủ và code. Bản content/en chỉ cần `title`, và gọi lại code bằng dòng ::code N::"""
    out = []
    for f in sorted((ROOT / "content/vi").glob("*.md")):
        m, vi = parse(f)
        title, body = {"vi": m["title"]}, {"vi": vi}
        g = ROOT / "content/en" / f.name
        if g.exists():
            code = re.findall(r"^```python\n.*?^```$", vi, re.S | re.M)
            me, en = parse(g)
            title["en"] = me["title"]
            body["en"] = re.sub(r"^::code (\d+)::$", lambda x: code[int(x[1]) - 1], en, flags=re.M)
        out.append(dict(id=m["id"], title=title, part=int(m["part"]), level=int(m["level"]), minutes=int(m["minutes"]),
                        prereq=m.get("prereq", "").split(), body=body, file=f.name))
    return out


def two(s):
    vi, _, en = s.partition(" / ")
    return {"vi": vi.strip(), "en": (en or vi).strip()}


def techniques():
    """Mỗi dòng: tên | năm | bài | arXiv hoặc URL | phát triển từ | ý tưởng (Việt) | idea (English)"""
    out, group, sub = [], "", ""
    for f in sorted((ROOT / "catalog/techniques").glob("*.txt")):
        for n, line in enumerate(f.read_text("utf8").splitlines(), 1):
            if line.startswith("### "): sub = line[4:]
            elif line.startswith("## "): group = line[3:]
            elif "|" in line and not line.startswith("#"):
                c = [x.strip() for x in line.split("|")]
                if len(c) != 7: sys.exit(f"{f.name} dòng {n}: cần 7 cột, đang có {len(c)}")
                out.append(dict(name=c[0], year=int(c[1]), lesson=c[2], ref=c[3], **{"from": c[4]}, idea={"vi": c[5], "en": c[6]},
                                group=two(group)["en"], groupName=two(group), sub=two(sub)))
    return out


def models():
    classic = []
    for line in (ROOT / "catalog/models_classic.txt").read_text("utf8").splitlines():
        if "|" in line and not line.startswith("#"):
            c = [x.strip() for x in line.split("|")]
            classic.append(dict(zip(["name", "org", "date", "scale", "type", "attention"], c), note={"vi": c[6], "en": c[7]}))
    new = json.loads((ROOT / "catalog/models_2026.json").read_text("utf8"))
    return sorted(new + classic, key=lambda m: m["date"], reverse=True)


def core(ls, ts, ms):
    """catalog/core.txt: đánh dấu bài, kỹ thuật và model cốt lõi. Phần còn lại trang web để trong "Đọc thêm"."""
    known, seen = {t["name"]: t for t in ts}, set()
    for x in ls + ts + ms: x["core"] = False
    for line in (ROOT / "catalog/core.txt").read_text("utf8").splitlines():
        if "|" not in line or line.startswith("#"): continue
        star, (who, names) = line.startswith("*"), [x.strip(" *") for x in line.split("|")]
        names = [x.strip() for x in names.split(";") if x.strip()]
        pool = {m["name"]: m for m in ms} if who == "models" else known
        if lost := [x for x in names if x not in pool or (who != "models" and pool[x]["lesson"] != who)]: sys.exit(f"core.txt, {who}: không thấy {lost}")
        for x in names: pool[x]["core"] = True
        if who != "models": seen.add(who); next(l for l in ls if l["id"] == who)["core"] = star
    if lost := {l["id"] for l in ls} - seen: sys.exit(f"core.txt thiếu bài: {lost}")


def load():
    parts = [dict(zip(("name", "why"), map(two, l.split("|")))) for l in (ROOT / "catalog/parts.txt").read_text("utf8").splitlines() if "|" in l]
    rf = ROOT / "catalog/radar.json"
    ls, ts, ms = lessons(), techniques(), models()
    core(ls, ts, ms)
    return dict(parts=parts, lessons=ls, techniques=ts, models=ms,
                radar=json.loads(rf.read_text("utf8")) if rf.exists() else {}, built=datetime.date.today().strftime("%d/%m/%Y"))


def write():
    d = load()
    js = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (ROOT / "site/data.js").write_text("window.COURSE=" + js + ";\n", "utf8")
    print(f"Xong: {len(d['lessons'])} bài, {len(d['techniques'])} kỹ thuật, {len(d['models'])} model")


if __name__ == "__main__": write()
