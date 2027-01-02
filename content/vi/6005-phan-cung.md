---
id: phan-cung
title: Phần cứng cho LLM: mô hình roofline, bộ nhớ, liên kết, năng lượng
part: 6
level: 2
minutes: 35
prereq: kv-cache
---
Vì sao GPU mạnh gấp đôi mà chữ ra không nhanh gấp đôi? Vì hầu hết thời gian chip **chờ dữ liệu**. Hiểu một công thức là đọc được mọi bảng thông số.

## Roofline

$$\text{tốc độ đạt được}=\min(\text{đỉnh tính toán},\ \text{băng thông}\times I)\qquad I=\frac{\text{số phép tính}}{\text{số byte đọc}}$$

::math::
**Nghĩa.** Tốc độ thật bị giới hạn bởi bên chậm hơn: **đầu bếp** (tính toán) hoặc **người bưng nguyên liệu** (băng thông). $I$ là số phép tính làm được trên mỗi byte mang tới.

**Vì sao.** Dùng $\min$ vì hai việc chạy nối nhau, nhanh một bên không cứu được bên kia. $I$ nhỏ nghĩa là mang tới một lần chỉ dùng được chút ít, nên bếp ngồi chờ.

**Ví dụ.** Chip đạt đỉnh 1.000 nghìn tỷ phép/giây, bộ nhớ 3 nghìn tỷ byte/giây. Sinh từng token có $I\approx2$: chỉ được $3\cdot2=6$ nghìn tỷ phép/giây, 0,6% sức chip. Muốn dùng hết chip cần $I\ge333$, nên phải gộp nhiều câu.
::endmath::

$I$ là **cường độ tính toán**. Mỗi chip có điểm gãy $I^*=\text{đỉnh}/\text{băng thông}$: dưới đó bị chặn bởi bộ nhớ, trên đó bị chặn bởi tính toán.

| Chip | bf16 (PFLOP/s, dày) | Bộ nhớ | Băng thông | $I^*$ |
|---|---|---|---|---|
| H100 SXM | 0,99 | 80 GB | 3,35 TB/s | ~295 |
| H200 | 0,99 | 141 GB | 4,8 TB/s | ~206 |
| B200 | 2,25 | 180 GB | 8 TB/s | ~281 |

Nguồn: [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/), [NVIDIA H200](https://www.nvidia.com/en-us/data-center/h200/), [InferenceX](https://inferencex.semianalysis.com/gpu-specs). Bảng quảng cáo thường ghi số **thưa** (gấp đôi) và FP8/FP4: luôn hỏi "độ chính xác nào, dày hay thưa". Thế hệ Rubin dùng HBM4 288 GB; băng thông công bố đã đổi từ 22 xuống 19,2 TB/s ([wccftech](https://wccftech.com/nvidia-official-statement-on-vera-rubin-spec-change/)), nên hãy xem trang chính thức trước khi mua.

**Cùng phép tính, vì sao viết khác lại nhanh hơn?** GELU trên một tensor lớn là nhiều phép nhỏ; nếu mỗi phép đọc và ghi lại toàn bộ tensor thì $I$ rất thấp. **Gộp kernel** (fusion) đọc một lần, tính hết, ghi một lần: $I$ tăng, tốc độ tăng dù số phép tính không đổi. `torch.compile` làm tự động; **Triton** cho viết kernel theo từng khối bằng Python; FlashAttention cũng cùng ý tưởng: tính từng khối vừa bộ nhớ nhanh thay vì ghi cả ma trận điểm ra HBM.

::more Nút thắt di chuyển theo đời chip::

Từ H100 sang B200, khối nhân ma trận nhanh gấp 2,25 lần, nhưng khối tính hàm mũ và băng thông bộ nhớ chung trên chip đứng yên. Kết quả là ở attention, thứ chậm nhất không còn là phép nhân mà là **hàm mũ của softmax**. [FlashAttention-4](https://www.together.ai/blog/flashattention-4) (3/2026) vì thế tính gần đúng $e^x$ bằng đa thức trên khối nhân–cộng thường, và xếp cho các khối chạy gối lên nhau. Bài học chung: mỗi đời chip phải đo lại xem đang chờ gì.

::end::

## Decode đói bộ nhớ, prefill đói tính toán

Sinh một token phải đọc **toàn bộ** trọng số: 2 byte mỗi tham số (bf16), làm 2 phép tính. Vậy $I=1$ với một câu, và $I=B$ khi gộp $B$ câu. Prefill xử lý $T$ token cùng lúc nên $I\approx T\cdot B$.

**Tính tay:** model 8B, bf16 là 16 GB. H100 đọc 3,35 TB/s, nên tối đa $3350/16\approx209$ token/giây cho một câu, dù chip có tính nhanh đến đâu. Lượng tử hóa 4 bit: khoảng 4 lần nhanh hơn, vì đọc ít hơn chứ không vì tính ít hơn.

```python
CHIPS = {"H100": (.989e15, 3.35e12), "H200": (.989e15, 4.8e12), "B200": (2.25e15, 8e12)}
def step_time(chip, params, batch, tokens=1, bytes_per_param=2):
    flops, bw = CHIPS[chip]; return max(2 * params * batch * tokens / flops, params * bytes_per_param / bw)      # overlap of compute and memory traffic
N = 8e9
for chip, (flops, bw) in CHIPS.items():
    print(f"{chip}: balance {flops / bw:4.0f} FLOP/byte | decode, tokens/s per user:", ", ".join(f"batch {b}: {1 / step_time(chip, N, b):.0f}" for b in (1, 64, 1024)), f"| prefill 8k tokens: {1e3 * step_time(chip, N, 1, 8192):.0f} ms")
print("4-bit weights on H100, batch 1:", round(1 / step_time("H100", N, 1, bytes_per_param=.5)), "tokens/s")
```

::play roofline::

Đây là **trần trên**: chưa kể KV cache (đọc riêng cho từng câu nên không gộp được), chi phí phần mềm, và không ai đạt 100% đỉnh. Chú ý: dưới điểm gãy, gộp thêm câu gần như **miễn phí**. Đó là lý do continuous batching quan trọng đến thế.

## Bậc thang bộ nhớ

| Tầng | Băng thông điển hình | Dung lượng |
|---|---|---|
| SRAM trên chip | hàng chục đến hàng nghìn TB/s | MB đến vài chục GB |
| HBM | 3–20 TB/s | 80–288 GB |
| Liên kết GPU–GPU (NVLink) | 0,9–3 TB/s | GPU bên cạnh |
| RAM máy chủ qua PCIe 5 x16 | ~0,064 TB/s mỗi chiều | hàng TB |
| Mạng 400 Gb/s | 0,05 TB/s | cả cụm |
| SSD NVMe | ~0,01 TB/s | hàng chục TB |

Từ HBM xuống SSD, tốc độ rơi hàng trăm đến hàng nghìn lần. Bước rơi mạnh nhất với người chạy LLM là từ NVLink sang PCIe: khoảng 14–47 lần; PCIe và mạng 400 Gb/s thì gần ngang nhau. Mọi mẹo hệ thống là để tránh xuống bậc: chia tensor chỉ đi qua NVLink, chia pipeline chịu được mạng, KV cache nguội mới đẩy xuống RAM.

## Các hướng chip

- **GPU** (NVIDIA, AMD): linh hoạt, phần mềm tốt nhất. **TPU, Trainium**: mảng tâm thu, dữ liệu chảy qua lưới nhân-cộng.
- **SRAM là chính** (Groq, Cerebras): decode cực nhanh, nhưng cần nhiều chip hoặc cả tấm wafer để chứa model.
- **Tách chip cho prefill và decode**: prefill cần tính, decode cần băng thông ([[kv-cache]]).
- **Máy cá nhân, bộ nhớ chung** (Apple, Ryzen AI): dung lượng lớn, băng thông vừa; hợp với **MoE** vì mỗi token chỉ đọc phần chuyên gia được chọn.

```python
def moe_decode(total_gb, active_gb, bw_gb): return bw_gb / total_gb, bw_gb / active_gb
for name, bw in (("laptop, 120 GB/s", 120), ("unified memory, 500 GB/s", 500), ("H100, 3350 GB/s", 3350)):
    dense, moe = moe_decode(18, 2, bw); print(f"{name:26s} dense 18 GB: {dense:5.0f} tok/s   MoE, 2 of 18 GB active: {moe:5.0f} tok/s")
```

## Năng lượng

Di chuyển dữ liệu tốn hơn tính nhiều. Số liệu cổ điển ở 45 nm (Horowitz 2014): nhân số thực 32 bit khoảng 3,7 pJ, đọc 32 bit từ DRAM khoảng 640 pJ, hơn **170 lần**. Chip mới giảm cả hai nhưng khoảng cách vẫn còn. Ước lượng cho một câu trả lời: $\text{Wh}=\frac{\text{công suất}\times\text{thời gian}}{\text{số câu cùng lô}}\times\text{PUE}$. Vì vậy hai yếu tố lớn nhất là **kích thước lô** và **độ dài đầu ra**. Muốn ra **khí thải** thì nhân thêm cường độ carbon của lưới điện (gCO₂/kWh), thứ thay đổi rất nhiều theo nơi đặt máy; và nhớ rằng cộng dồn hàng tỷ câu trả lời có thể vượt cả lần huấn luyện.

```quiz
Q: Vì sao decode một câu không dùng hết GPU?
A: Mỗi token phải đọc toàn bộ trọng số mà chỉ làm khoảng 1 phép tính mỗi byte, xa dưới điểm gãy vài trăm của chip.
Q: Model 8B bf16 trên bộ nhớ 3,35 TB/s: trần tốc độ một câu?
A: 3350/16 ≈ 209 token/giây.
Q: Vì sao gộp lô gần như miễn phí khi lô còn nhỏ?
A: Trọng số chỉ đọc một lần cho cả lô; thời gian do băng thông quyết định cho đến khi chạm trần tính toán.
Q: Vì sao MoE hợp với máy có bộ nhớ lớn nhưng băng thông vừa?
A: Mỗi token chỉ đọc các chuyên gia được chọn, nên số byte mỗi token nhỏ dù model to.
```
