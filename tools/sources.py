"""Gom mọi nguồn có trong bài học và danh mục rồi ghi vào README.md.  Chạy: python tools/sources.py
Tiêu đề lấy từ trang gốc một lần, lưu ở catalog/sources.json, nên lần sau chỉ hỏi những nguồn mới.  Tiêu đề lấy sai thì sửa thẳng trong tệp đó."""
import json, re, sys, time, urllib.parse, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from build import ROOT, load
from check import title
from update import FEEDS, INDEXES

CACHE = ROOT / "catalog/sources.json"
SITES = {"huggingface.co": "Hugging Face", "together.ai": "Together AI", "anthropic.com": "Anthropic", "platform.claude.com": "Anthropic", "qdrant.tech": "Qdrant", "primeintellect.ai": "Prime Intellect", "allenai.org": "Ai2",
         "research.google": "Google Research", "bair.berkeley.edu": "BAIR (Berkeley)", "thinkingmachines.ai": "Thinking Machines", "lilianweng.github.io": "Lilian Weng", "vllm.ai": "vLLM", "docs.vllm.ai": "vLLM",
         "magazine.sebastianraschka.com": "Sebastian Raschka", "sebastianraschka.com": "Sebastian Raschka", "mistral.ai": "Mistral AI", "openai.com": "OpenAI", "weaviate.io": "Weaviate", "hamel.dev": "Hamel Husain", "nousresearch.com": "Nous Research",
         "nvidia.com": "NVIDIA", "developer.nvidia.com": "NVIDIA", "distill.pub": "Distill", "philschmid.de": "Philipp Schmid", "huyenchip.com": "Chip Huyen", "crfm.stanford.edu": "Stanford CRFM", "thegradient.pub": "The Gradient",
         "cameronrwolfe.substack.com": "Cameron Wolfe", "eugeneyan.com": "Eugene Yan", "transformer-circuits.pub": "Transformer Circuits", "github.com": "GitHub"}
PAPER = re.compile(r"arxiv\.org|doi\.org|aclanthology\.org|jmlr\.org|proceedings\.mlr\.press|papers\.nips\.cc|usenix\.org|\.pdf$")


def collect(d):
    """{url: {"part": phần đầu tiên dùng tới, "name": tên kỹ thuật hoặc chữ của liên kết}}"""
    part, out = {l["id"]: l["part"] for l in d["lessons"]}, {}
    for t in d["techniques"]:
        for u in re.findall(r"\d{4}\.\d{4,5}|https?://\S+", t["ref"]):
            out.setdefault("https://arxiv.org/abs/" + u if u[0].isdigit() else u, dict(part=part[t["lesson"]], name=t["name"]))
    for l in d["lessons"]:
        for text, u in re.findall(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", re.sub(r"^```.*?^```$", "", l["body"]["en"], flags=re.S | re.M)):
            out.setdefault(re.sub(r"(arxiv\.org/abs/[\d.]+?)v\d+$", r"\1", u), dict(part=l["part"], name=text))
    return out


def titles(urls):
    have = json.loads(CACHE.read_text("utf8")) if CACHE.exists() else {}
    new = [u for u in urls if u not in have]; ax = [u for u in new if "arxiv.org/abs/" in u]
    for i in range(0, len(ax), 100):
        xml = urllib.request.urlopen("https://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(u.split("/abs/")[1] for u in ax[i:i + 100]), timeout=90).read().decode("utf8")
        for e in xml.split("<entry>")[1:]: have["https://arxiv.org/abs/" + re.search(r"abs/(.+?)(v\d+)?</id>", e)[1]] = re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", e, re.S)[1])
        time.sleep(3)                                            # arXiv yêu cầu cách nhau 3 giây
    rest = [u for u in new if u not in ax]
    with ThreadPoolExecutor(6) as pool:
        for u, t in zip(rest, pool.map(title, rest)):
            if not t.startswith(("KHÔNG", "(tệp")): have[u] = t  # không đọc được tiêu đề thì dùng tên trong bài
    CACHE.write_text(json.dumps(dict(sorted(have.items())), ensure_ascii=False, indent=0) + "\n", "utf8")
    return have


def section(d, have):
    import html
    src, ref = collect(d), {l["id"]: l for l in d["lessons"]}
    def line(u):
        t = re.sub(r"\s+", " ", re.sub(r"</?[a-z]+>", "", html.unescape(have.get(u) or src[u]["name"]))).replace("**", "")
        t = re.sub(r" - ACL Anthology$|[{}]", "", t) if PAPER.search(u) else re.sub(r"\s+[|–—·\\-]\s+[^|–—·\\]{2,60}$|^GitHub - ", "", t)   # bỏ tên trang ở cuối
        return f"- [{re.sub(r'([\\[\\]<>])', r'\\\1', t)}]({u})"
    web, papers = {}, {}
    for u in src:
        if PAPER.search(u): papers.setdefault(src[u]["part"], []).append(u); continue
        host = re.sub(r"^www\.", "", urllib.parse.urlparse(u).netloc); web.setdefault(SITES.get(host, "Other sites"), []).append(u)
    out = [f"**{sum(map(len, web.values()))} web pages and {sum(map(len, papers.values()))} papers** are linked from the lessons and the technique map. The lists below are generated from the course content by `python tools/sources.py`.", "",
           "### Blogs, documentation and reports", ""]
    for s in sorted(web, key=lambda s: (s == "Other sites", -len(web[s]), s)): out += [f"<details><summary><b>{s}</b> ({len(web[s])})</summary>", "", *sorted(map(line, web[s])), "", "</details>"]
    out += ["", "### Papers, by course part", "", "Each paper is listed once, under the first part that uses it.", ""]
    for i in sorted(papers): out += [f"<details><summary><b>Part {i}. {d['parts'][i]['name']['en']}</b> ({len(papers[i])})</summary>", "", *sorted(map(line, papers[i])), "", "</details>"]
    return "\n".join(out)


def path(d):
    """Lộ trình trong README: mỗi phần có bài cốt lõi và bài tùy chọn."""
    out = []
    for i, p in enumerate(d["parts"]):
        L = [l for l in d["lessons"] if l["part"] == i]; opt = [l for l in L if not l["core"]]
        out += [f"#### Part {i}. {p['name']['en']}", "", p["why"]["en"], "", *[f"- {l['title']['en']}" for l in L if l["core"]]]
        if opt: out += ["", f"<details><summary>Optional: {len(opt)} lessons</summary>", "", *[f"- {l['title']['en']}" for l in opt], "", "</details>"]
        out.append("")
    return "\n".join(out)


def stats(d):
    c = [l for l in d["lessons"] if l["core"]]
    return (f"**{len(c)} core lessons** (about {round(sum(l['minutes'] for l in c) / 60)} hours), {len(d['lessons']) - len(c)} optional lessons, "
            f"{sum(t['core'] for t in d['techniques'] if next(l for l in c + d['lessons'] if l['id'] == t['lesson'])['core'])} core techniques out of {len(d['techniques']):,} catalogued, {len(d['models'])} models.")


def feeds():
    return "\n".join(f"- {n}: <{u if isinstance(u, str) else u[0]}>" for n, u in sorted({**FEEDS, **INDEXES}.items()))


def write(d=None):
    d = d or load(); f = ROOT / "README.md"; s = f.read_text("utf8")
    for k, v in dict(stats=stats(d), path=path(d), feeds=feeds(), sources=section(d, titles(sorted(collect(d))))).items():
        s, n = re.subn(rf"(<!-- {k} -->\n).*?(<!-- /{k} -->)", lambda m: m[1] + v.rstrip("\n") + "\n" + m[2], s, flags=re.S)
        if n != 1: sys.exit(f"README.md thiếu dấu <!-- {k} -->")
    f.write_text(s, "utf8"); print("README.md:", Counter("paper" if PAPER.search(u) else "web" for u in collect(d)))


if __name__ == "__main__": write()
