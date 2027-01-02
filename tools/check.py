"""Kiểm tra khóa học: chạy mọi đoạn code trong bài, kiểm tra liên kết, playground, câu hỏi.
  python tools/check.py            kiểm tra tất cả
  python tools/check.py attention  chỉ các bài có id chứa chữ này
  python tools/check.py --refs     hỏi arXiv xem từng mã bài báo ứng với tiêu đề nào"""
import contextlib, io, json, os, re, sys, time, traceback, urllib.error, urllib.parse, urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "2")     # để 4 tiến trình không giành CPU
from build import ROOT, load

sys.stdout.reconfigure(encoding="utf8")


def refs(d):
    ids = sorted({t["ref"] for t in d["techniques"] if re.fullmatch(r"\d{4}\.\d{4,5}", t["ref"])} |
                 {i for l in d["lessons"] for i in re.findall(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", l["body"]["vi"])})
    who = {}
    for t in d["techniques"]: who.setdefault(t["ref"], []).append(t["name"])
    with ThreadPoolExecutor(6) as pool:                       # DOI và ACL Anthology: hỏi tiêu đề từng địa chỉ
        urls = sorted({t["ref"] for t in d["techniques"] if t["ref"].startswith("http")})
        for u, name in zip(urls, pool.map(title, urls)): print(u, "|", ", ".join(who[u]), "=>", name)
    for i in range(0, len(ids), 200):
        url = "https://export.arxiv.org/api/query?max_results=200&id_list=" + ",".join(ids[i:i + 200])
        for wait in (20, 40, 60, 0):                          # arXiv trả 429 khi bị hỏi dồn: chờ rồi hỏi lại
            try: xml = urllib.request.urlopen(url, timeout=90).read().decode("utf8"); break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 503) or not wait: raise
                time.sleep(wait)
        got = {re.search(r"abs/(\d{4}\.\d{4,5})", e)[1]: re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", e, re.S)[1]) for e in xml.split("<entry>")[1:]}
        for a in ids[i:i + 200]: print(a, "|", ", ".join(who.get(a, ["(trong bài)"])), "=>", got.get(a, "KHÔNG TÌM THẤY"))
        if i + 200 < len(ids): time.sleep(3)      # arXiv yêu cầu cách nhau 3 giây


def title(u, tries=4):
    try:
        ask = lambda x: urllib.request.urlopen(urllib.request.Request(x, headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read().decode("utf8", "replace")
        if "doi.org/" in u: return json.loads(ask("https://api.crossref.org/works/" + urllib.parse.quote(u.split("doi.org/")[1])))["message"]["title"][0]
        if (body := ask(u)).startswith("%PDF"): return "(tệp PDF, mở được; đọc tên bằng mắt)"
        return re.sub(r"\s+", " ", re.search(r'citation_title" content="([^"]+)|<title[^>]*>(.*?)</title>', body, re.S).expand(r"\1\2")).strip()
    except urllib.error.HTTPError as e:                      # Crossref chặn khi hỏi dồn: chờ rồi hỏi lại
        if e.code == 429 and tries: time.sleep(6 - tries); return title(u, tries - 1)
        return f"KHÔNG KIỂM ĐƯỢC ({e})"
    except Exception as e: return f"KHÔNG KIỂM ĐƯỢC ({e})"


def run(job):
    file, body = job; ns, out = {"__name__": "__main__"}, ""
    codes = re.findall(r"^```python\n(.*?)^```$", body, re.S | re.M)
    for i, code in enumerate(codes):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf): exec(compile(code, f"{file}#{i + 1}", "exec"), ns)
        except Exception: return i + 1, out, [f"{file} đoạn {i + 1}:\n" + "".join(traceback.format_exc().splitlines(True)[-4:])]
        out += f"--- {file} đoạn {i + 1}\n{buf.getvalue().rstrip()}\n"
    return len(codes), out, []


def main():
    d = load()
    if "--refs" in sys.argv: return refs(d)
    pat = next((a for a in sys.argv[1:] if not a.startswith("-")), "")
    ids = {l["id"] for l in d["lessons"]}
    plays = set(re.findall(r"^PLAY\['?([\w-]+)'?\] =", (ROOT / "site/playgrounds.js").read_text("utf8"), re.M))
    bad, blocks = [], 0
    names = Counter(t["name"].lower() for t in d["techniques"])
    bad += [f"kỹ thuật bị ghi hai lần: {n}" for n, c in names.items() if c > 1]
    for t in d["techniques"]:
        if t["lesson"] not in ids: bad.append(f"kỹ thuật {t['name']}: không có bài {t['lesson']}")
    core = [l["id"] for l in d["lessons"] if l["core"]]         # bài cốt lõi không được đòi học trước một bài tùy chọn hay bài đứng sau
    bad += [f"{l['file']}: bài cốt lõi cần {p}, nhưng bài đó là tùy chọn hoặc đứng sau" for l in d["lessons"] if l["core"] for p in l["prereq"] if p not in core[:core.index(l["id"])]]
    for l in d["lessons"]:
        vi, en = l["body"]["vi"], l["body"].get("en")
        if en is None: bad.append(f"{l['file']}: chưa có bản tiếng Anh")
        for lang, body in l["body"].items():
            where = f"{lang}/{l['file']}"
            for x in l["prereq"] + re.findall(r"\[\[([\w-]+)\]\]", re.sub(r"```.*?^```", "", body, flags=re.S | re.M)):
                if x not in ids: bad.append(f"{where}: liên kết tới bài không tồn tại: {x}")
            for p in re.findall(r"^::play (.*?)::$", body, re.M):
                if p not in plays: bad.append(f"{where}: không có playground {p}")
            tags = re.findall(r"^::(more|end)\b", body, re.M)
            if tags != ["more", "end"] * (len(tags) // 2): bad.append(f"{where}: khung ::more:: và ::end:: không khớp")
            prose = re.sub(r"^```.*?^```$", "", body, flags=re.S | re.M)        # mỗi công thức lớn phải có khung Nghĩa, Vì sao, Ví dụ ngay sau
            box = r"\s*^::math::\n\*\*%s\*\*.+?\n\n\*\*%s\*\*.+?\n\n\*\*%s\*\*.+?\n::endmath::$" % ((r"Nghĩa\.", r"Vì sao\.", r"Ví dụ\.") if lang == "vi" else (r"Meaning\.", r"Why\.", r"Example\."))
            bad += [f"{where}: công thức chưa có khung giải thích: {m[0][:60]}" for m in re.finditer(r"\$\$.+?\$\$", prose, re.S) if not re.compile(box, re.M).match(prose, m.end())]
            if "```quiz" not in body: bad.append(f"{where}: thiếu quiz")
            if re.search(r"\\[ \t]+(#|$)", "".join(re.findall(r"^```(?:text|bash|sh)$.*?^```", body, re.S | re.M)), re.M): bad.append(f"{where}: có chữ hoặc dấu cách sau \\ nối dòng, lệnh sẽ bị cắt")
        if en:
            for what, rx in (("đoạn code", r"^```python$"), ("câu hỏi", r"^Q:"), ("playground", r"^::play"), ("mục", r"^## "), ("khung đọc thêm", r"^::more "), ("khung công thức", r"^::math::$")):
                a, b = (len(re.findall(rx, t, re.M)) for t in (vi, en))
                if a != b: bad.append(f"{l['file']}: số {what} lệch, vi={a} en={b}")
            a, b = (Counter(re.findall(r"\]\(http[^)]+\)|\[\[[\w-]+\]\]", re.sub(r"```.*?^```", "", t, flags=re.S | re.M))) for t in (vi, en))
            if a != b: bad.append(f"{l['file']}: liên kết hai bản khác nhau: {[*(a - b), *(b - a)]}")
    figs = set(re.findall(r"^fig\('([\w-]+)'", (ROOT / "site/fig-lessons.js").read_text("utf8"), re.M)); used = set()
    for l in d["lessons"]:                                     # phần dẫn: câu hỏi, nối bài, lời thường, hình
        g = l.get("guide")
        if not g or set(g) != {"vi", "en"}: bad.append(f"{l['file']}: thiếu phần dẫn trong content/guide"); continue
        f = {k: re.findall(r"^::fig ([\w-]+)::$", v["plain"], re.M) for k, v in g.items()}; used |= set(f["vi"])
        if f["vi"] != f["en"] or not f["vi"]: bad.append(f"{l['file']}: phần dẫn thiếu hình, hoặc hai ngôn ngữ dùng hình khác nhau")
        bad += [f"{l['file']}: không có hình {x}" for x in f["vi"] if x not in figs]
        if any(not v["q"] or not v["next"] or (not v["link"] and l["id"] != core[0]) for v in g.values()): bad.append(f"{l['file']}: phần dẫn thiếu câu hỏi hoặc câu nối")
    bad += [f"hình {x} không được bài nào dùng" for x in figs - used]
    sw = (ROOT / "sw.js").read_text("utf8"); off = set(re.findall(r"'((?:site/)[\w./-]+\.\w+|index\.html|manifest\.webmanifest)'", sw.split("const FILES")[1].split("];")[0])) | {f"site/vendor/fonts/KaTeX_{x}.woff2" for x in re.findall(r"'([\w-]+)'", sw.split("const KATEX")[1].split("];")[0])}
    have = {"index.html", "manifest.webmanifest"} | {p.relative_to(ROOT).as_posix() for p in (ROOT / "site").rglob("*") if p.suffix in (".js", ".css", ".png", ".woff2")}
    bad += [f"sw.js: danh sách tệp để học khi mất mạng bị lệch: {x}" for x in sorted(off ^ have)]
    from sources import collect                               # nạp ở đây vì sources.py cũng dùng tệp này
    readme = (ROOT / "README.md").read_text("utf8")
    bad += [f"README.md chưa có nguồn {u} (chạy python tools/sources.py)" for u in collect(d) if f"]({u})" not in readme]
    todo = [l for l in d["lessons"] if pat in l["id"]]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:      # mỗi bài một tiến trình độc lập, tối đa 4
        for l, (n, out, err) in zip(todo, pool.map(run, [(l["file"], l["body"]["vi"]) for l in todo])):
            blocks += n; bad += err
            if pat or "-v" in sys.argv: print(out, end="")
    print(f"\n{len(ids)} bài, {blocks} đoạn code, {len(plays)} playground, {len(bad)} lỗi")
    for b in bad: print("LỖI", b)
    sys.exit(bool(bad))


if __name__ == "__main__": main()
