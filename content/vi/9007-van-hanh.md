---
id: van-hanh
title: Vận hành: quan sát, triển khai dần, phát hiện trôi, sự cố
part: 9
level: 2
minutes: 40
prereq: llm-judge phuc-vu
---
Phần mềm thường hỏng thì báo lỗi. Hệ LLM hỏng thì vẫn trả lời, lịch sự và sai. Vì vậy phải **chủ động đi tìm** lỗi.

## Ghi gì cho mỗi yêu cầu

Một **vết** (trace) cho mỗi yêu cầu, một **đoạn** (span) cho mỗi lần gọi model, truy hồi, công cụ:

- phiên bản **model + prompt + chỉ mục + công cụ** (thiếu một thứ là không tái hiện được);
- token vào, ra, trúng cache, tiền; TTFT và tổng thời gian; lý do dừng;
- mã đoạn đã truy hồi, công cụ đã gọi;
- phản hồi: bấm thích, sửa lại, hỏi lại, bỏ đi. Tín hiệu **ngầm** nhiều hơn nút bấm hàng chục lần.

Chuẩn chung: **OpenTelemetry GenAI** (`gen_ai.request.model`, `gen_ai.usage.input_tokens`...). Chuẩn này [chuyển sang kho riêng](https://github.com/open-telemetry/semantic-conventions-genai) và còn đang phát triển, nên hãy gom tên thuộc tính vào một chỗ. Nội dung câu hỏi thường **không** được ghi mặc định; muốn ghi thì che dữ liệu cá nhân và đặt hạn xóa trước.

## Đánh giá ngoại tuyến và trực tuyến

| | Ngoại tuyến | Trực tuyến |
|---|---|---|
| Khi nào | trước khi phát hành | liên tục |
| Dữ liệu | tập cố định + lỗi cũ | mẫu lưu lượng thật |
| Trả lời câu hỏi | có tệ đi không? | có đang tệ đi không? |

Vòng khép kín: lỗi thật → người soát → vào tập ngoại tuyến → không tái phát. Giám khảo LLM chấm một phần lưu lượng, và chính giám khảo phải được **hiệu chỉnh với người** ([[llm-judge]]).

## Triển khai dần

**Bóng** (chạy song song, không trả cho khách) → **chim hoàng yến** 1–5% → 50% → 100%, có nút lùi trong một phút. Lỗi thống kê hay gặp: nhìn bảng điều khiển mỗi giờ và dừng ngay khi thấy "có ý nghĩa".

```python
import numpy as np
rng = np.random.default_rng(0)
def false_alarm(looks, z_crit, n=4000, p=.9, trials=3000):
    a, b = rng.random((trials, n)) < p, rng.random((trials, n)) < p                      # old and new are IDENTICAL
    at = np.linspace(n / looks, n, looks).astype(int); ca, cb = a.cumsum(1)[:, at - 1] / at, b.cumsum(1)[:, at - 1] / at
    m = (ca + cb) / 2; z = np.abs(ca - cb) / np.sqrt(2 * m * (1 - m) / at + 1e-12); return (z > z_crit).any(1).mean()
print("chance of declaring a difference between two identical versions")
for k in (1, 5, 20): print(f"  look {k:2d} times: z > 1.96 -> {false_alarm(k, 1.96):.0%}    stricter z > 3 -> {false_alarm(k, 3.):.1%}")
```

::play abtest::

Hoặc chốt trước cỡ mẫu và chỉ nhìn một lần, hoặc dùng ngưỡng chặt hơn (kiểm định tuần tự). Riêng chỉ số **an toàn** thì dừng ngay, báo nhầm còn hơn bỏ sót.

## Trôi (drift)

Ba thứ có thể đổi mà bạn không đụng gì: **người dùng** (chủ đề mới), **kho tài liệu**, **model phía nhà cung cấp**. Theo dõi phân bố đầu vào:

$$\mathrm{PSI}=\sum_i(q_i-p_i)\ln\frac{q_i}{p_i}$$

::math::
**Nghĩa.** Chia câu hỏi thành nhóm. $p_i$ là tỉ lệ nhóm $i$ lúc trước, $q_i$ là tỉ lệ bây giờ. PSI cộng mức thay đổi của mọi nhóm.

**Vì sao.** Nhóm tăng thì cả $q_i-p_i$ lẫn $\ln\frac{q_i}{p_i}$ đều dương; nhóm giảm thì cả hai đều âm. Tích luôn dương nên các nhóm không bù trừ cho nhau. $\ln$ làm nhóm nhỏ tăng gấp đôi cũng được chú ý.

**Ví dụ.** Câu hỏi về lương từ 20% lên 40%, phần còn lại từ 80% xuống 60%: $0{,}2\cdot\ln2+(-0{,}2)\cdot\ln0{,}75=0{,}139+0{,}058=0{,}196$. Nằm giữa 0,1 và 0,25: cần để ý.
::endmath::

Quy ước: dưới 0,1 ổn; 0,1–0,25 để ý; trên 0,25 xem ngay.

```python
topics = ["billing", "shipping", "returns", "login", "other"]; base = np.array([.35, .30, .20, .10, .05])
def psi(p, q): q = np.clip(q, 1e-4, None); return float(((q - p) * np.log(q / p)).sum())
for name, true in (("normal day", base), ("new product launch", np.array([.25, .22, .15, .08, .30]))):
    q = rng.multinomial(1000, true) / 1000; k = np.abs(q - base).argmax(); print(f"{name:19s} PSI {psi(base, q):.3f}   biggest change: {topics[k]} {base[k]:.0%} -> {q[k]:.0%}")
```

Chạy thêm một bộ **câu cố định** mỗi ngày: đầu vào không đổi mà điểm đổi thì model hoặc hệ thống đã đổi. Khóa phiên bản model khi nhà cung cấp cho phép.

## Lỗi hiếm mà nặng: chưa thấy chưa phải là không có

Bạn thử 100 câu, không câu nào lộ dữ liệu khách hàng. Có thể nói "hệ thống không bao giờ lộ" không? Với lỗi hiếm, điều nói được là một **mức trần**:

$$p_{\max}\approx\frac{3}{n}\qquad\text{(khi thử }n\text{ lần và thấy 0 lỗi)}$$

::math::
**Nghĩa.** $n$ là số lần thử, tất cả đều sạch. $p_{\max}$ là tỉ lệ lỗi lớn nhất vẫn còn hợp lý, ở mức tin cậy 95%. Tên quen gọi: **quy tắc số ba**.

**Vì sao.** Nếu tỉ lệ lỗi thật là $p$, khả năng $n$ lần đều sạch là $(1-p)^n\approx e^{-pn}$. Khi con số này dưới 5% thì "không thấy gì" trở nên khó tin. Giải $e^{-pn}=0{,}05$ được $pn=-\ln0{,}05\approx3$.

**Ví dụ.** 100 lần sạch: lỗi vẫn có thể tới 3%. 300 lần sạch: tới 1%. Muốn nói "dưới 1 phần 10.000" phải thử 30.000 lần. Và 100 lần thử sẽ bỏ qua một lỗi 1% trong $0{,}99^{100}=37\%$ số trường hợp.
::endmath::

::play rareerr::

Vì vậy với lỗi **không bao giờ được xảy ra**, đừng trông vào thử nghiệm: hãy chặn bằng code để nó không thể xảy ra. Quy tắc này cũng chỉ đúng với loại câu bạn đã thử; kẻ tấn công thì cố tình tìm loại chưa thử.

**Tìm lỗi hiếm nhanh hơn: đọc theo tầng.** Chia nhật ký thành nhóm khả nghi (thử lại nhiều lần, phiên dài bất thường, bị chê) và nhóm thường. Đọc nhiều hơn ở nhóm khả nghi, rồi khi tính tỉ lệ chung thì **trả lại đúng trọng lượng** cho từng nhóm:

$$\hat p=\sum_h W_h\,\hat p_h$$

::math::
**Nghĩa.** $h$ chạy qua các nhóm. $W_h$ là phần của nhóm trong **toàn bộ** nhật ký, $\hat p_h$ là tỉ lệ lỗi bạn đếm được khi đọc nhóm đó.

**Vì sao.** Bạn cố ý đọc nhóm khả nghi nhiều hơn thực tế, nên tính gộp sẽ thổi phồng tỉ lệ lỗi. Nhân với $W_h$ là đưa mỗi nhóm về đúng cỡ thật của nó.

**Ví dụ.** Nhóm khả nghi chiếm 5% nhật ký, đọc 100 thấy 20 lỗi. Nhóm thường chiếm 95%, đọc 100 thấy 1 lỗi. Đúng: $0{,}05\cdot20\%+0{,}95\cdot1\%=1{,}95\%$. Tính gộp $21/200=10{,}5\%$ là sai gấp năm lần.
::endmath::

```python
reviews, T = 200, 20000                                                                    # we can read 200 conversations; T = repeated experiments
share, bad_sus, bad_rest = .05, .20, .002                                                  # 5% look suspicious; 20% of those and 0.2% of the rest are truly bad
truth = share * bad_sus + (1 - share) * bad_rest
rand = rng.binomial(reviews, truth, T)                                                     # plan A: 200 at random
sus, rest = rng.binomial(100, bad_sus, T), rng.binomial(100, bad_rest, T)                  # plan B: 100 suspicious + 100 ordinary
est = {"A random": rand / reviews, "B no weights": (sus + rest) / reviews, "B weighted": share * sus / 100 + (1 - share) * rest / 100}
print(f"truth {truth:.2%}   errors found: plan A {rand.mean():.1f}, plan B {(sus + rest).mean():.1f}")
for k, x in est.items(): print(f"{k:13s} average estimate {x.mean():6.2%}   typical error {np.sqrt(((x - truth) ** 2).mean()):.2%}")
```

Cùng công đọc 200 cuộc, đọc theo tầng tìm được nhiều lỗi gấp khoảng tám lần để đem sửa, **và** ước lượng tỉ lệ chung cũng chính xác hơn. Luôn giữ một phần đọc ngẫu nhiên: đó là nơi duy nhất lộ ra loại lỗi mà bạn chưa biết để nghi ngờ.

## Các loại cache

1. **Prefix cache**: an toàn, luôn nên bật. 2. **Trùng khít**: cùng đầu vào, trả lại đầu ra cũ. 3. **Cache theo nghĩa**: câu *gần giống* dùng lại câu trả lời. Nguy hiểm:

```python
def vec(s): w = s.lower().split(); return {t: w.count(t) for t in w}
def cos(a, b): a, b = vec(a), vec(b); return sum(a[t] * b.get(t, 0) for t in a) / (sum(v * v for v in a.values()) * sum(v * v for v in b.values())) ** .5
pairs = [("how do i cancel my order today", "how do i cancel my order", True), ("how do i cancel my order", "how can i call off a purchase", True),
         ("can i return a used phone", "can i not return a used phone", False), ("price of plan a per month", "price of plan b per month", False)]
for a, b, same in pairs: print(f"similarity {cos(a, b):.2f}   {'same answer' if same else 'DIFFERENT answer'}   {a!r} / {b!r}")
```

Hai câu **khác đáp án** lại giống nhau hơn câu cùng ý khác chữ. Embedding thật đỡ hơn đếm từ, nhưng phủ định, con số và tên riêng vẫn là điểm yếu. Nếu dùng: chỉ cho câu hỏi chung, tách theo khách hàng và quyền, đo tỉ lệ trả nhầm.

::more Đọc phản hồi của người dùng::

Rất ít người bấm nút thích. Phần lớn phản hồi nằm trong hành vi:

| Hành vi | Thường nghĩa là | Cẩn thận |
|---|---|---|
| Hỏi lại cùng ý, "không, ý tôi là…" | trả lời sai hoặc lạc đề | có khi câu đầu của người dùng còn thiếu |
| Sửa rồi mới dùng | gần đúng; bản sửa là **cặp dữ liệu quý** | cần được đồng ý trước khi đem huấn luyện |
| Bấm tạo lại | chưa hài lòng | hoặc chỉ tò mò muốn xem bản khác |
| Chép câu trả lời | có ích | hoặc chép để đi hỏi nơi khác |
| Bỏ đi giữa chừng | thất vọng | hoặc đã có đủ điều cần |

- Người chịu phản hồi **không đại diện** cho mọi người: thường là người rất vui hoặc rất bực.
- Hỏi đúng lúc, và hỏi điều cụ thể: "Đã giải quyết được chưa?" tốt hơn năm ngôi sao.
- Vòng quay dữ liệu (data flywheel): dùng thật → tìm lỗi → thêm vào bộ kiểm thử → sửa → dùng tốt hơn. Giá trị nằm ở khâu **người đọc và chọn lọc**, không phải ở việc gom thật nhiều nhật ký.

::end::

::more Con người trong vòng lặp: bốn cái bẫy::

**Human-in-the-loop** là để người duyệt những ca rủi ro hoặc model không chắc. Nó không tự động an toàn:

- **Thiên lệch tin máy** (automation bias): duyệt 200 ca đúng liên tiếp thì ca 201 được bấm "đồng ý" mà không đọc. Hãy trộn vào vài ca sai đã biết để đo xem người duyệt còn tỉnh không, và bắt nêu lý do ở ca quan trọng.
- **Vòng phản hồi**: gợi ý của model trở thành dữ liệu huấn luyện lần sau, nên lỗi tự củng cố. Đánh dấu câu nào do máy viết, và giữ một phần do người làm từ đầu.
- **Chỉ số thay thế** (proxy): đo "số lượt thích" thay cho "giải quyết được việc" thì tối ưu ra câu trả lời dễ chịu ([[an-toan]]). Định kỳ đối chiếu với kết quả thật.
- **Lệch giữa huấn luyện và phục vụ** (training–serving skew): lúc chạy thật, chữ được làm sạch khác, thiếu một trường, hoặc sai khuôn chat. Dùng **chung một đoạn code** tiền xử lý cho cả hai bên, và so đầu vào đã tokenize.

::end::

## Hàng rào và bảo mật

**Vào**: giới hạn độ dài, phát hiện dữ liệu cá nhân, tấn công. **Ra**: đúng định dạng, có căn cứ, không lộ bí mật, liên kết an toàn. Hàng rào phải **nhanh** và có số đo báo nhầm. Danh sách kiểm: OWASP Top 10 cho LLM; nổi bật là prompt injection, lộ dữ liệu, chuỗi cung ứng, tin đầu ra quá mức, quyền quá rộng, và **chi tiêu không giới hạn** (đặt trần theo người dùng).

## Khi nhà cung cấp gặp sự cố

- Hết giờ rõ ràng; thử lại có **lùi dần và ngẫu nhiên**, tối đa vài lần; **ngắt mạch** khi lỗi liên tục.
- Phương án dự phòng: model khác (đã **đo trước** với prompt của bạn), rồi câu trả lời tĩnh, rồi chuyển người.
- Nói thật với người dùng khi chất lượng giảm.

## Sổ tay sự cố

Phát hiện → **lùi phiên bản** trước, tìm nguyên nhân sau → lấy vết yêu cầu → thêm bài kiểm tra → ghi lại. Làm được "lùi một phút" chỉ khi prompt, chỉ mục và cấu hình đều **có phiên bản** như mã nguồn.

```quiz
Q: Vì sao phải ghi phiên bản prompt và chỉ mục, không chỉ model?
A: Đổi bất kỳ thứ nào cũng đổi câu trả lời; thiếu một thứ thì không tái hiện được lỗi.
Q: Nhìn kết quả A/B 20 lần với ngưỡng 1,96 thì sao?
A: Tỉ lệ báo nhầm vượt xa 5% vì mỗi lần nhìn là một cơ hội để nhiễu vượt ngưỡng.
Q: Thử 600 lần không lần nào lộ dữ liệu. Nói được gì?
A: Với loại câu đã thử, tỉ lệ lộ có lẽ dưới $3/600=0{,}5\%$. Chưa phải là không bao giờ.
Q: Đọc 100 phiên khả nghi và 100 phiên thường rồi cộng gộp tỉ lệ lỗi thì sai ở đâu?
A: Nhóm khả nghi bị đọc quá tỉ lệ thật, nên con số bị thổi phồng. Phải nhân mỗi nhóm với phần thật của nó trong nhật ký.
Q: Rủi ro của cache theo nghĩa?
A: Câu giống về chữ nhưng khác nghĩa (phủ định, tên, số) nhận nhầm câu trả lời, hoặc lộ dữ liệu giữa các khách hàng.
Q: Bộ câu cố định chạy hằng ngày phát hiện điều gì?
A: Thay đổi ở model hoặc hệ thống, vì đầu vào không đổi.
```
