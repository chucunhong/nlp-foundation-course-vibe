"""Quét bài báo mới và tìm thứ khóa học còn thiếu. Chỉ dùng thư viện chuẩn, không gửi gì ngoài câu truy vấn.
  python tools/update.py          quét arXiv, Hugging Face và các blog kỹ thuật, ghi catalog/radar.json rồi dựng lại trang
  python tools/update.py --test   chạy thử phần xếp loại, không cần mạng
Kết quả chỉ là danh sách đọc: bài báo, bài blog được xếp theo từ khóa, chưa ai thẩm định."""
from email.utils import parsedate_to_datetime
import datetime, html, json, re, sys, time, urllib.parse, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import build
from build import ROOT, load

# id bài học -> các mẫu (regex, không phân biệt hoa thường). Khớp ở tiêu đề nặng gấp 3 lần ở tóm tắt.
TOPICS = {
    "tim-kiem-thuc-chien": r"chunking|filtered (vector )?search|hnsw|hybrid search|query rewriting|relevance feedback|multi-?vector|vector (search|database|quantization)",
    "danh-gia-agent": r"agent\w* (evaluat|benchmark)|time horizon|long-horizon (task|agent|benchmark)|rubric-based (evaluat|grad)|user simulat",
    "ung-dung": r"deep research|text-to-sql|document (extraction|understanding)|customer (support|service)|voice agent|content moderation|tutoring",
    "phan-tich-loi": r"decision model|\bjev\b|error analysis|calibrat|(llm|ai|product|agent\w*) evals?\b|eval(uation)? awareness|benchmark (flaw|error|contamination)",
    "agent-chay-dai": r"long-running|tool search|programmatic tool|code execution with mcp|\bmcp\b|context reset|subagent|multi-agent (system|harness)|managed agents",
    "du-lieu": r"pre-?training corpus|open dataset|web corpus|deduplicat|data filtering|synthetic data",
    "ngon-ngu-hoc": r"psycholinguist|surprisal|theory of mind|minimal pair|human reading|linguistic (knowledge|competence)",
    "tokenization": r"tokeni[sz]|byte-level|subword", "word-embedding": r"word embedding|static embedding", "hmm-crf": r"named entity|sequence label", "cu-phap": r"dependency pars|syntactic|coreference|semantic pars",
    "dich-may": r"machine translation|low-resource translation", "chu-de": r"topic model", "phan-loai": r"text classification|sentiment|intent detection", "vi-tri": r"positional encoding|position embedding|\brope\b|length generali[sz]ation",
    "toi-uu": r"optimizer|muon\b|learning rate|second-order", "attention-hieu-qua": r"multi-head latent|grouped-query|kv compression|attention head", "sparse-attention": r"sparse attention|long[- ]context|attention sink",
    "tuyen-tinh": r"linear attention|state[- ]space|\bmamba|recurrent language|delta(net| attention)", "moe": r"mixture[- ]of[- ]experts|\bmoe\b|expert routing", "residual-loop": r"looped|recurrent depth|hyper-connection|latent reasoning|recursive (model|transformer)|residual stream",
    "diffusion-lm": r"diffusion (large )?language|masked diffusion|discrete diffusion|block diffusion", "da-phuong-thuc": r"vision-language|multimodal|omni-?modal|audio language|video understanding", "pretrain": r"pre-?training data|scaling law|data mixture|data curation|model collapse",
    "phan-tan": r"distributed training|pipeline parallel|communication-efficient|fault toleran", "peft": r"\blora\b|low-rank adapt|parameter-efficient", "can-chinh": r"alignment|preference optimi|\brlhf\b|\bdpo\b|reward model|reward hacking",
    "rl-suy-luan": r"\bgrpo\b|chain-of-thought|reasoning model|verifiable reward|\brlvr\b|test-time (scaling|compute)|process reward", "chung-cat": r"distill", "giai-ma": r"decoding strateg|constrained decoding|structured (output|generation)|sampling method",
    "kv-cache": r"kv[- ]cache|prefill|disaggregat|inference engine", "luong-tu": r"quanti[sz]|low-bit|pruning", "speculative": r"speculative|draft model", "dense-retrieval": r"dense retriev|embedding model|rerank|late interaction|sparse retriev",
    "ann": r"nearest neighbo|vector (search|database)", "rag": r"retrieval-augmented|\brag\b|chunking", "rag-nang-cao": r"graphrag|agentic (rag|search)|deep research|knowledge graph", "prompt": r"prompt (optimi|engineer)|in-context learning|context engineering",
    "agent": r"\bagents?\b|tool (use|call)|computer use|\bmcp\b", "rag-eval": r"(evaluat|benchmark)\w* .{0,40}(rag|retrieval-augmented)|groundedness|faithfulness|citation", "llm-judge": r"llm[- ]as[- ]a?[- ]?judge|\bjudges?\b|autorater|rubric",
    "benchmark": r"benchmark|contamination|leaderboard", "giai-thich": r"interpretab|sparse autoencoder|circuit|steering vector|probing", "an-toan": r"jailbreak|prompt injection|hallucinat|safety|watermark|privacy|bias", "do-do-phan-loai": r"calibration|conformal|uncertainty",
    "trich-xuat": r"information extraction|relation extraction|event extraction|text-to-sql|natural language inference", "hoi-dap": r"question answering|summari[sz]ation|dialogue|fact[- ]check", "da-ngu": r"multilingual|cross-lingual|low-resource language|vietnamese|code-switch",
    "tieng-noi": r"\bspeech\b|text-to-speech|\btts\b|\basr\b|audio codec|full-duplex|voice agent", "hoc-lien-tuc": r"continual learning|unlearning|knowledge edit|model edit|test-time training|catastrophic forgetting",
    "rl-agent": r"agentic (rl|reinforcement)|rubric|(rl|reinforcement learning) .{0,40}agents?\b", "harness": r"harness|agent memory|long-term memory|self-improv|self-evolv|context (engineering|compaction)",
    "mo-hinh-sinh": r"flow matching|variational auto|energy-based|consistency model|normalizing flow", "quy-nguon": r"data attribution|influence function|training data attribution|representation geometry|linear representation", "may-tim-kiem": r"click model|unbiased learning to rank|search engine|inverted index", "giam-sat": r"scalable oversight|weak-to-strong|reward hacking|sandbagging|cot monitor|chain-of-thought monitor|\bdebate\b|ai control",
    "y-nghia": r"semantic role|word sense|abstract meaning|knowledge graph (completion|embedding)|pragmatic|implicature|morpholog", "cay": r"gradient boost|random forest|decision tree|tabular (data|foundation)",
    "it-nhan": r"active learning|weak(ly)? supervis|data augmentation|few-shot classif|semi-supervised", "tri-nho-dai": r"long-term memory|memory[- ]augmented|prompt compression|context compression|recurrent memory", "khai-quat": r"grokking|double descent|generalization (theory|bound)|neural tangent|implicit bias", "bieu-dat": r"expressiv|formal language|\bdyck\b|chomsky|circuit complexity|hopfield",
    "ghep-model": r"model merging|(llm|model) (routing|router|ensemble|cascade)|mixture-of-agents", "suy-luan-hieu-qua": r"efficient reasoning|overthink|latent reasoning|continuous thought|adaptive thinking|reasoning (length|budget)|faithful\w* .{0,30}(cot|chain|reasoning)",
    "phan-cung": r"\bgpu\b|accelerator|energy (consumption|efficien)|hardware|\bfpga\b", "mien-khac": r"code generation|theorem prov|\blean\b|tabular|time[- ]series|generative recommend|protein|vision-language-action|\bvla\b|world model",
    "phuc-vu": r"(llm|inference) serving|\bslo\b|goodput|autoscal|request schedul|load balanc", "chay-cuc-bo": r"on-device|edge (device|inference)|consumer (gpu|hardware)|\bgguf\b|laptop|smartphone", "fine-tune-thuc-te": r"instruction data|data selection|fine-tuning (recipe|practice)",
    "du-an-cuoi": r"prediction-powered|cuped|online (evaluation|experiment)", "rag-thuc-te": r"document pars|enterprise (rag|search)|access control|production rag", "agent-thuc-te": r"tool design|agent (reliability|deployment|permission)|sandbox", "van-hanh": r"observability|monitoring|drift|guardrail|semantic cache|a/b test",
}
NAME = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{3,}[a-z]*(?:-?[A-Z0-9][A-Za-z0-9]*)?|[A-Z][A-Za-z]+-\d+(?:\.\d+)?)\b")
COMMON = set("LLM LLMs VLM VLMs MLLM MLLMs GPU GPUs CPU API APIs NLP RAG SFT RL RLHF GPT MLP CNN RNN SOTA OOD GitHub ArXiv ChatGPT OpenAI DeepSeek HuggingFace PyTorch JSON HTML SQL PDF OCR ASR TTS QA KV MoE CoT ICL AUC ROC BLEU WER FLOPs AIME MATH IoU MSE KL SVD PCA RGB IDE URL USA NVIDIA".split())


def get(url):
    for i in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "course-updater/1.0"}), timeout=60).read().decode("utf8")
        except Exception as e:
            err = e; time.sleep(4 * (i + 1))
    print("Không tải được", url.split("?")[0], "-", err); return ""


def arxiv(n=600):
    q = "cat:cs.CL OR cat:cs.IR OR (cat:cs.LG AND abs:%22language model%22)".replace(" ", "+")
    out = []
    for s in range(0, n, 200):
        xml = get(f"https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate&sortOrder=descending&start={s}&max_results=200")
        for e in xml.split("<entry>")[1:]:
            f = lambda t: re.sub(r"\s+", " ", html.unescape(re.search(rf"<{t}>(.*?)</{t}>", e, re.S)[1])).strip()
            out.append(dict(id=re.search(r"abs/([\d.]+?)(?:v\d+)?<", e)[1], title=f("title"), date=f("published")[:10], abstract=f("summary"), votes=0))
        if s + 200 < n: time.sleep(3)          # arXiv yêu cầu cách nhau 3 giây
    return out


def daily():
    raw = get("https://huggingface.co/api/daily_papers?limit=100")
    return [dict(id=p["id"], title=re.sub(r"\s+", " ", p["title"]), date=p["publishedAt"][:10], abstract=re.sub(r"\s+", " ", p.get("summary", "")), votes=p.get("upvotes", 0)) for p in (x["paper"] for x in (json.loads(raw) if raw else []))]



# Blog và tài liệu của người làm: nhiều kỹ thuật xuất hiện ở đây trước, hoặc không bao giờ thành bài báo.
FEEDS = {"Lilian Weng": "https://lilianweng.github.io/index.xml", "Sebastian Raschka": "https://magazine.sebastianraschka.com/feed", "Hugging Face": "https://huggingface.co/blog/feed.xml",
         "vLLM": "https://vllm.ai/blog/rss.xml", "PyTorch": "https://pytorch.org/blog/feed/", "NVIDIA": "https://developer.nvidia.com/blog/feed/", "Google Research": "https://research.google/blog/rss/",
         "OpenAI": "https://openai.com/news/rss.xml", "Qdrant": "https://qdrant.tech/articles/index.xml", "Weaviate": "https://weaviate.io/blog/rss.xml", "Hamel Husain": "https://hamel.dev/index.xml",
         "Eugene Yan": "https://eugeneyan.com/rss/", "Interconnects": "https://www.interconnects.ai/feed", "Cameron Wolfe": "https://cameronrwolfe.substack.com/feed", "Maarten Grootendorst": "https://newsletter.maartengrootendorst.com/feed",
         "Philipp Schmid": "https://www.philschmid.de/rss", "Simon Willison": "https://simonwillison.net/atom/entries/",
         "BAIR": "https://bair.berkeley.edu/blog/feed.xml", "Ai2": "https://allenai.org/rss.xml", "Mistral": "https://mistral.ai/rss.xml", "Stanford CRFM": "https://crfm.stanford.edu/feed.xml", "Together AI": "https://www.together.ai/blog/rss.xml"}
INDEXES = {"Anthropic Engineering": ("https://www.anthropic.com/engineering", "https://www.anthropic.com/research/"), "Thinking Machines": ("https://thinkingmachines.ai/blog/",) * 2, "Prime Intellect": ("https://www.primeintellect.ai/blog", "https://www.primeintellect.ai/blog/")}
VENDOR = {"OpenAI", "NVIDIA", "Google Research", "Hugging Face", "Mistral", "Together AI", "Prime Intellect"}      # nhiều bài quảng bá: chỉ giữ khi tiêu đề nói đúng chủ đề, và không giữ chủ đề "agent" chung chung
# INDEXES: không có RSS: đọc liên kết ở trang mục lục


def feed(site, xml):
    """RSS hoặc Atom -> danh sách bài. Nội dung là của người khác: chỉ lấy chữ, chỉ nhận liên kết https."""
    out = []
    for e in re.findall(r"<(?:item|entry)\b.*?</(?:item|entry)>", xml, re.S):
        f = lambda *tags: next((m[1] for t in tags if (m := re.search(rf"<{t}\b[^>]*>(.*?)</{t}>", e, re.S))), "")
        plain = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", s))))).strip()
        link = plain(f("link")) or (m[1] if (m := re.search(r'<link\b[^>]*href="([^"]+)"', e)) else ""); when = plain(f("pubDate", "published", "updated", "dc:date"))
        try: date = (parsedate_to_datetime(when) if "," in when else datetime.datetime.fromisoformat(when.replace("Z", "+00:00"))).date().isoformat()
        except ValueError: continue
        if link.startswith("https://"): out.append(dict(id=link, site=site, title=plain(f("title")), date=date, abstract=plain(f("description", "summary", "content:encoded", "content"))[:2000], votes=0))
    return out


def index(site, url, page):
    path = urllib.parse.urlparse(url).path; slugs = dict.fromkeys(re.findall(rf'href="(?:https://[^/"]+)?{re.escape(path)}([a-z0-9-]+)/?"', page))
    return [dict(id=url + s, site=site, title=s.replace("-", " ").capitalize(), date=datetime.date.today().isoformat(), abstract="", votes=0, seen=1) for s in slugs]      # seen: ngày là ngày thấy lần đầu


def blogs():
    with ThreadPoolExecutor(8) as pool:
        a = [p for x in pool.map(lambda kv: feed(kv[0], get(kv[1])), FEEDS.items()) for p in x]; b = [p for x in pool.map(lambda kv: index(kv[0], kv[1][1], get(kv[1][0])), INDEXES.items()) for p in x]
    return a + b


def new_models(days=90):
    """Model vừa lên OpenRouter: ngày, ngữ cảnh, giá niêm yết. Nguồn công khai, không cần khóa."""
    raw = get("https://openrouter.ai/api/v1/models"); cut = time.time() - days * 86400
    ms = [m for m in (json.loads(raw)["data"] if raw else []) if m["created"] >= cut and ":" not in m["id"]]
    price = lambda m, k: round(float(m["pricing"].get(k) or 0) * 1e6, 4)
    return [dict(id=m["id"], date=datetime.date.fromtimestamp(m["created"]).isoformat(), context=m.get("context_length") or 0, input=price(m, "prompt"), output=price(m, "completion")) for m in sorted(ms, key=lambda m: -m["created"])]


def topic(p):
    s = {k: 3 * len(re.findall(rx, p["title"], re.I)) + min(2, len(re.findall(rx, p["abstract"], re.I))) for k, rx in TOPICS.items()}
    k = max(s, key=s.get)
    return k if s[k] >= 2 else ""


def emerging(papers, known):
    """Tên riêng xuất hiện trong ít nhất 3 bài báo mà khóa học chưa nhắc tới."""
    seen = defaultdict(list)
    for p in papers:
        for n in set(NAME.findall(p["title"] + ". " + p["abstract"])): seen[n].append(p["title"])
    r = [dict(name=n, count=len(t), example=t[0]) for n, t in seen.items() if len(t) >= 3 and n not in COMMON and n.rstrip("s") not in COMMON and n.lower() not in known]
    return sorted(r, key=lambda x: -x["count"])[:60]


def main():
    d = load(); ids = {l["id"] for l in d["lessons"]}
    if miss := set(TOPICS) - ids: sys.exit(f"TOPICS trỏ tới bài không tồn tại: {miss}")
    f = ROOT / "catalog/radar.json"; was = json.loads(f.read_text("utf8")) if f.exists() else {}; old = was.get("items", [])
    if "--test" in sys.argv:
        t = lambda a, b="": topic(dict(title=a, abstract=b))
        assert t("Faster Speculative Decoding with Draft Models") == "speculative" and t("GraphRAG for Agentic Search") == "rag-nang-cao" and t("A Study of Owls") == ""
        assert emerging([dict(title="FooNet works", abstract="")] * 3, set())[0]["name"] == "FooNet" and not emerging([dict(title="FooNet", abstract="")] * 3, {"foonet"})
        rss = "<rss><item><title><![CDATA[Filtered <b>vector search</b>]]></title><link>https://x.y/a</link><pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate><description>&lt;p&gt;HNSW&lt;/p&gt;</description></item><item><title>Bad</title><link>javascript:alert(1)</link><pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate></item></rss>"
        got = feed("X", rss); assert len(got) == 1 and got[0]["title"] == "Filtered vector search" and got[0]["date"] == "2026-12-21" and got[0]["abstract"] == "HNSW" and topic(got[0]) == "tim-kiem-thuc-chien"
        atom = '<entry><title>A</title><link href="https://x.y/b"/><updated>2026-12-20T01:02:03Z</updated></entry>'; assert feed("X", atom)[0]["id"] == "https://x.y/b"
        assert [p["id"] for p in index("X", "https://x.y/blog/", '<a href="/blog/tool-search">..</a><a href="/about/">')] == ["https://x.y/blog/tool-search"]
        return print("Phần xếp loại và đọc blog chạy đúng")
    new, models = arxiv() + daily(), new_models()
    if not new: sys.exit("Không lấy được bài nào; giữ nguyên dữ liệu cũ")
    by = {}
    for p in old + new:                        # gộp theo mã, giữ số bình chọn cao nhất
        q = by.get(p["id"], p); by[p["id"]] = {**p, "votes": max(p["votes"], q["votes"])}
    cut = (datetime.date.today() - datetime.timedelta(days=60)).isoformat()
    for p in by.values(): p["lesson"] = topic(p); p["abstract"] = p["abstract"] if len(p["abstract"]) <= 420 else p["abstract"][:420].rsplit(" ", 1)[0] + "…"
    items = sorted((p for p in by.values() if p["lesson"] and p["date"] >= cut), key=lambda p: (p["votes"], p["date"]), reverse=True)[:500]
    posts = {p["id"]: p for p in was.get("posts", [])}; first = {k: p["date"] for k, p in posts.items() if p.get("seen")}
    for p in blogs(): p["date"] = first.get(p["id"], p["date"]); posts[p["id"]] = p
    year = (datetime.date.today() - datetime.timedelta(days=365)).isoformat(); short = lambda s: s if len(s) <= 300 else s[:300].rsplit(" ", 1)[0] + "…"
    posts = {(p["site"], p["title"].lower()): p for p in sorted(posts.values(), key=lambda p: p["date"], reverse=True)}      # cùng trang, cùng tên: giữ bản cũ nhất
    posts = sorted(({**p, "lesson": k, "abstract": short(p["abstract"])} for p in posts.values() if p["date"] >= year and (k := topic(p)) and not (p["site"] in VENDOR and (k == "agent" or not re.search(TOPICS[k], p["title"], re.I)))), key=lambda p: p["date"], reverse=True)[:400]
    text = " ".join(l["body"]["vi"] for l in d["lessons"]) + " ".join(t["name"] + " " + t["from"] for t in d["techniques"]) + " ".join(m["name"] + " " + m["attention"] for m in d["models"])
    known = {w.lower() for w in re.findall(r"[A-Za-z][\w.-]*\w", text)} | {n.lower() for n in NAME.findall(text)}
    f.write_text(json.dumps(dict(updated=datetime.date.today().strftime("%d/%m/%Y"), items=items, posts=posts, emerging=emerging(new, known), models=models), ensure_ascii=False, indent=0), "utf8")
    print(f"{len(new)} bài đã quét, giữ {len(items)} bài, {len(posts)} bài blog, {len(models)} model mới, {len({p['id'] for p in items} - {p['id'] for p in old})} bài mới"); build.write()


if __name__ == "__main__": main()
