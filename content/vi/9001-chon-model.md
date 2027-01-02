---
id: chon-model
title: Chọn model: chất lượng, chi phí, API hay tự chạy
part: 9
level: 1
minutes: 35
prereq: ho-model benchmark
---
Chọn model là bài toán **đủ tốt với giá thấp nhất**, không phải tìm model đứng đầu bảng xếp hạng. Trình tự dưới đây tránh được phần lớn sai lầm đắt tiền.

## Trình tự

1. **Viết 50–200 ví dụ thật** của việc bạn cần, kèm cách chấm. Chưa có bước này thì mọi so sánh đều là cảm giác.
2. Chạy **model mạnh nhất** trước. Nó cũng làm không được? Vấn đề ở đề bài, dữ liệu hoặc cách chấm.
3. Hạ dần: model nhỏ hơn, mức suy luận thấp hơn, đến khi điểm tụt quá ngưỡng.
4. Tính tiền theo **một việc hoàn thành**, không theo một triệu token.
5. Chỉ xét tự chạy khi có lý do rõ (bên dưới).

## Lọc nhanh bằng ràng buộc

| Câu hỏi | Loại bớt |
|---|---|
| Dữ liệu được phép rời hệ thống không? | API ngoài |
| Cần tiếng Việt, ảnh, âm thanh? | model không hỗ trợ; tự đo, đừng tin quảng cáo |
| Đầu vào dài nhất? | ngữ cảnh ngắn; nhớ rằng chất lượng giảm trước khi chạm giới hạn |
| Người dùng chờ được bao lâu? | model suy luận dài |
| Giấy phép cho thương mại? | một số trọng số mở |
| Cần khóa phiên bản nhiều năm? | API có lịch ngừng model |

## Tính tiền API

$$\text{chi phí}=n_{\text{mới}}\,p_{\text{vào}}+n_{\text{cache}}\,p_{\text{đọc cache}}+n_{\text{ra}}\,p_{\text{ra}}$$

::math::
**Nghĩa.** Ba loại token, ba giá: token vào mới, token vào đọc lại từ cache, token ra. $n$ là số lượng, $p$ là giá mỗi token.

**Vì sao.** Đọc cache rẻ vì máy lấy lại kết quả đã tính. Token ra đắt nhất vì phải sinh từng cái một, còn token vào được xử lý cả loạt.

**Ví dụ.** Giá giả định cho một triệu token: vào 4 đô, đọc cache 0,2 đô, ra 20 đô. Một câu có 1.000 token mới, 10.000 token cache, 500 token ra: $0{,}004+0{,}002+0{,}010=0{,}016$ đô. Phần ra ít token nhất mà tốn nhất.
::endmath::

$n_{ra}$ **gồm cả phần suy nghĩ** dù bạn không thấy. Giá ví dụ dưới đây lấy từ [bảng giá Claude](https://platform.claude.com/docs/en/about-claude/pricing) tháng 12/2026; giá đổi thường xuyên, hãy thay số của bạn.

```python
PRICE = {"small": (.10, .01, .50), "medium": (2., .10, 10.), "large": (4., .20, 20.)}         # $/1M tokens: input, cache read, output (Haiku 5.5, Sonnet 5.6, Opus 5.6)
def cost(model, prefix, fresh, out, hit=1., batch=False):
    i, c, o = PRICE[model]; usd = (prefix * (hit * c + (1 - hit) * 1.25 * i) + fresh * i + out * o) / 1e6        # a miss pays the 1.25x cache-write price
    return usd * (.5 if batch else 1)
print("per 1,000 requests: 6,000-token fixed prefix + 500 new + 400 output")
for m in PRICE: print(f"  {m:7s} no reuse ${1000 * cost(m, 6000, 500, 400, 0):6.2f}   90% cache hits ${1000 * cost(m, 6000, 500, 400, .9):6.2f}   + batch ${1000 * cost(m, 6000, 500, 400, .9, True):6.2f}")

def per_success(price_call, p_ok, human_fix): return price_call + (1 - p_ok) * human_fix        # every failure costs someone's time
print("\ncost per finished task when a failure costs a human $0.50")
for m, p in (("small", .80), ("medium", .93), ("large", .97)): print(f"  {m:7s} success {p:.0%}: model ${cost(m, 6000, 500, 400, .9):.4f} + failures = ${per_success(cost(m, 6000, 500, 400, .9), p, .5):.4f}")
```

Dòng cuối là điểm chính: khi thất bại tốn công người, model "đắt" thường **rẻ nhất**. Tỉ lệ thành công ở đây là số giả định; hãy thay bằng số đo ở bước 1.

::play cost::

## Đòn bẩy giảm tiền, theo thứ tự

1. **Cache phần đầu**: đặt phần cố định (chỉ dẫn, công cụ, tài liệu) lên trước, phần thay đổi xuống cuối. Một dấu thời gian ở đầu prompt là mất sạch cache.
2. **Bớt đầu ra**: yêu cầu ngắn, giảm mức suy luận.
3. **Batch** cho việc không gấp: thường nửa giá.
4. **Bớt đầu vào**: rerank rồi chỉ đưa vài đoạn ([[rag]]).
5. **Model nhỏ hơn / xếp tầng** ([[ghep-model]]), **chưng cất** ([[chung-cat]]). Làm sau cùng vì có thể mất chất lượng.

## Tự chạy có rẻ hơn không?

Lý do **chính đáng**: dữ liệu không được ra ngoài, cần fine-tune sâu, lưu lượng lớn và **đều**, độ trễ tại chỗ. Lý do yếu: "miễn phí". GPU tính tiền cả lúc rảnh.

```python
def self_host(gpu_hour, tokens_per_s, utilization): return gpu_hour / (tokens_per_s * utilization * 3600) * 1e6
print("cost per 1M output tokens on a $2.50/hour GPU that peaks at 3,000 tokens/s (assumed numbers)")
for u in (.02, .1, .3, .7): print(f"  used {u:4.0%} of the time: ${self_host(2.5, 3000, u):6.2f}")
```

Quyết định nằm ở **mức sử dụng**, không ở giá GPU. Nhớ cộng công vận hành, dự phòng, và lưu lượng giờ cao điểm.

## Có vừa GPU không?

$$\text{VRAM}\approx\underbrace{N\cdot\tfrac{\text{bit}}{8}}_{\text{trọng số}}+\underbrace{\text{số câu}\times\text{độ dài}\times 2L\,n_{kv}\,d_{head}\cdot 2}_{\text{KV cache, 16 bit}}+\text{dự phòng 10\%}$$

::math::
**Nghĩa.** Bộ nhớ = chỗ cho **trọng số** (cố định) + chỗ cho **KV cache** (tăng theo số người dùng và độ dài) + một ít dự phòng. $N$ là số tham số.

**Vì sao.** Chia 8 để đổi bit ra byte. Hai số 2 ở phần cache: một cho K và V, một cho 2 byte mỗi số. Trọng số chỉ nạp một lần, nhưng mỗi cuộc trò chuyện phải có cache riêng.

**Ví dụ.** Model 8 tỷ tham số ở 4 bit: 4 GB. Cache với $L=32$, $n_{kv}=8$, $d_{head}=128$: 131.072 byte mỗi token; 4 câu × 8.000 token là 4,2 GB. Cộng 10%: khoảng 9 GB. Vừa card 12 GB, nhưng 8 câu cùng lúc thì không.
::endmath::

::play fit::

> **Bẫy:** điểm benchmark công khai cao không bảo đảm gì cho việc của bạn: đề có thể đã lọt vào dữ liệu huấn luyện, prompt được chỉnh riêng ([[benchmark]]). Bộ 100 câu của chính bạn đáng tin hơn.

::more Dữ liệu nhạy cảm: suy luận bảo mật::

Mã hóa thông thường bảo vệ dữ liệu khi **truyền** và khi **lưu**. Lúc model đọc câu hỏi thì dữ liệu vẫn phải được giải mã, và ai kiểm soát máy đó có thể đọc được. **Suy luận bảo mật** (confidential inference) thu hẹp chỗ hở này:

1. Việc giải mã chỉ diễn ra trong một vùng cách ly nhỏ, có bộ nhớ được bảo vệ.
2. Vùng đó đưa ra **bằng chứng** (attestation): một mã băm cho biết đang chạy đúng phần mềm nào.
3. Máy chủ giữ khóa kiểm tra bằng chứng, khớp thì mới trao khóa giải mã.

Cách này cũng bảo vệ trọng số của model. Nó không chống được mọi thứ: bạn vẫn phải tin phần cứng, tin đoạn mã đã được duyệt, và câu trả lời vẫn có thể lộ thông tin. [Bài viết của Anthropic](https://www.anthropic.com/research/confidential-inference-trusted-vms) mô tả một thiết kế và nói rõ đó mới là nghiên cứu ban đầu. Khi chọn nhà cung cấp, hãy hỏi: dữ liệu được giải mã ở đâu, ai xem được, giữ bao lâu, và có bằng chứng gì.

::end::

::more Đổi sang model khác: prompt không tự chuyển theo::

Prompt đã được chỉnh, dù vô tình, cho đúng một model. Đổi model, kể cả lên **phiên bản mới hơn của cùng dòng**, điểm có thể tụt. [Một ví dụ được kể lại](https://applied-llms.org/): chuyển giữa hai bản gpt-3.5-turbo làm việc phân loại ý định giảm 10%.

1. Ghim phiên bản đang chạy; ghi lại ngày nó bị ngừng.
2. Chạy bộ kiểm thử với prompt **y nguyên** trên model mới, rồi đọc các câu **mới hỏng**.
3. **Bỏ bớt trước khi thêm**: nhiều câu nhắc được viết để chữa tật của model cũ, và có thể gây hại ở model mới.
4. Đo lại cả độ dài, chi phí, tỉ lệ từ chối, định dạng và lời gọi công cụ, không chỉ độ đúng.
5. Chạy ngầm song song, rồi chuyển dần ([[van-hanh]]).

Để đỡ phụ thuộc một nhà cung cấp, đặt một **cổng model** (gateway) ở giữa: một địa chỉ chung lo khóa, hạn mức, ghi nhật ký, thử lại và chuyển dự phòng. Nó giúp đổi địa chỉ dễ hơn, nhưng **không** thay được bước 2 và 3.

::end::

```quiz
Q: Vì sao nên thử model mạnh nhất trước?
A: Để biết bài toán có giải được không; nếu nó cũng hỏng thì lỗi ở đề, dữ liệu hoặc cách chấm.
Q: Vì sao model đắt có thể rẻ hơn?
A: Tính theo việc hoàn thành: mỗi lần thất bại tốn công người sửa, lớn hơn nhiều tiền token.
Q: Yếu tố nào quyết định tự chạy có rẻ không?
A: Mức sử dụng GPU; GPU rảnh vẫn tính tiền.
Q: Đặt ngày giờ ở đầu prompt gây hại gì?
A: Phần đầu thay đổi mỗi lần nên không câu nào dùng lại được cache.
```
