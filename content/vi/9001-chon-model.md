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

::play fit::

> **Bẫy:** điểm benchmark công khai cao không bảo đảm gì cho việc của bạn: đề có thể đã lọt vào dữ liệu huấn luyện, prompt được chỉnh riêng ([[benchmark]]). Bộ 100 câu của chính bạn đáng tin hơn.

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
