---
id: pretrain
title: Pretrain: dữ liệu và định luật tỉ lệ
part: 5
level: 2
minutes: 45
prereq: mini-gpt toi-uu
---
Pretrain là phần đắt nhất và ít được công khai nhất. Hai câu hỏi quyết định: **dữ liệu nào** và **model lớn cỡ nào với bao nhiêu dữ liệu**.

## Đường ống dữ liệu

Bản đồ các bộ dữ liệu có tên, từ C4 đến môi trường RL: [[du-lieu]].

1. **Thu thập**: Common Crawl, sách, code, bài báo, diễn đàn.
2. **Trích chữ**: bỏ HTML, menu, quảng cáo (trafilatura).
3. **Nhận dạng ngôn ngữ**: fastText.
4. **Lọc theo luật**: quá ngắn, quá nhiều ký tự lạ, lặp dòng (bộ luật C4, Gopher).
5. **Khử trùng lặp**: khớp chính xác, MinHash ([[tien-xu-ly]]), theo nghĩa. Trùng lặp làm mô hình học vẹt.
6. **Lọc chất lượng bằng mô hình**: FineWeb-Edu dùng bộ phân loại "có giá trị giáo dục"; DCLM tương tự.
7. **Bỏ nhiễm**: loại đoạn trùng n-gram với bộ kiểm tra.
8. **Dữ liệu cá nhân, an toàn, giấy phép.**
9. **Trộn tỉ lệ**: code, toán, đa ngữ. DoReMi tối ưu tỉ lệ tự động.
10. **Đóng gói**: nối các tài liệu thành chuỗi dài cố định, ngăn bằng token kết thúc.

**Dữ liệu tổng hợp** (Phi, Cosmopedia, Nemotron): LLM viết lại hoặc viết mới. Mạnh nhưng dễ nghèo đa dạng; huấn luyện lặp trên chính đầu ra của mình mà không có dữ liệu thật dẫn tới **sụp đổ mô hình**.

**Quyền dùng dữ liệu.** Đọc được không có nghĩa là được dùng. Ba lớp cần xem riêng: **giấy phép** của tác phẩm (mã nguồn mở cũng có điều kiện), **điều khoản** của trang web, và **robots.txt** (tín hiệu cho máy thu thập, theo quy ước chứ không phải khóa kỹ thuật). Luật về huấn luyện trên tác phẩm có bản quyền khác nhau giữa các nước và đang thay đổi. Bộ chỉ gồm dữ liệu công cộng hoặc giấy phép mở (Common Pile) tồn tại vì lý do này. Việc nên làm: lưu nguồn gốc và giấy phép của **từng tài liệu** ngay lúc thu thập, để sau này gỡ ra được.

## Định luật tỉ lệ

Loss giảm theo **lũy thừa** của tài nguyên, đều đến mức dự đoán được trước khi chạy:

$$L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}$$

::math::
**Nghĩa.** Loss = phần **không ai tránh được** ($E$) + phần do **model còn nhỏ** + phần do **dữ liệu còn ít**.

**Vì sao.** Đo thực tế thấy cứ nhân đôi $N$ thì phần thứ hai giảm cùng một tỉ lệ; đó chính là dạng lũy thừa $1/N^\alpha$. Hai phần đứng riêng nên chỉ tăng một bên thì bên kia thành nút cổ chai: vì vậy phải tăng cả hai.

**Ví dụ.** Với $\alpha=0{,}3$: model to gấp đôi thì phần thứ hai còn $2^{-0{,}3}=81\%$; to gấp 10 còn 50%. Muốn giảm một nửa phải trả gấp 10, nên tiến bộ rất đắt.
::endmath::

$N$ tham số, $D$ token, $E$ là entropy không thể giảm của ngôn ngữ. Chi phí $C\approx6ND$ FLOP.

- **Kaplan 2020**: ưu tiên model to.
- **Chinchilla 2022**: phải tăng đều hai bên. Quy tắc gần đúng: **20 token cho mỗi tham số**.
- **Thực tế từ 2023**: huấn luyện "quá mức" (LLaMA 3 8B: 15 nghìn tỷ token, gần 1.900 token mỗi tham số), vì model nhỏ dùng rẻ hơn mãi về sau.

**Tính tay:** ngân sách $C=10^{23}$ FLOP. $C=6N\cdot20N=120N^2$, nên $N=\sqrt{10^{23}/120}\approx29$ tỷ tham số, $D\approx580$ tỷ token.

::play scaling::

```python
import numpy as np
def chinchilla(N, D, E=1.8172, A=482.01, a=.3478, B=2085.43, b=.3658): return E + A / N ** a + B / D ** b     # refit by Besiroglu et al. 2024
print("compute    best N    tokens    tokens/param   loss")
for C in (1e21, 1e23, 1e25):
    N = np.logspace(8, 13, 4000); L = chinchilla(N, C / (6 * N)); i = L.argmin()
    print(f"{C:.0e}  {N[i]/1e9:7.1f}B {C/(6*N[i])/1e9:9.0f}B {C/(6*N[i]**2):10.0f}   {L[i]:8.3f}")

H100, util = 1e15, .4                                          # rough effective FLOP/s: about 1e15 peak at bf16, 40% used
C = 6 * 8e9 * 15e12
print(f"8B params on 15T tokens: {C:.1e} FLOP = {C / (H100 * util) / 3600 / 1e6:.2f}M H100-hours")
```

> **Bẫy, một bài học về tái lập:** bộ hệ số in trong bài Chinchilla ($E=1.69, A=406.4, \alpha=0.34, B=410.7, \beta=0.28$) cho tỉ lệ 50–120, không phải 20. [Besiroglu và cộng sự (2024)](https://arxiv.org/abs/2404.10102) khớp lại dữ liệu, thấy bản công bố khớp sai, và hệ số mới (dùng trong code trên) cho đúng khoảng 20. Hãy thử thay số cũ vào.

## Năng lực trỗi dậy?

Một số khả năng có vẻ xuất hiện đột ngột khi model lớn lên. Schaeffer (2023) chỉ ra phần lớn do **độ đo gián đoạn**: đúng cả đáp án 10 chữ số mới được điểm. Nếu xác suất đúng mỗi chữ số tăng mượt từ 0,8 lên 0,98, thì xác suất đúng cả 10 nhảy từ 0,11 lên 0,82.

```python
for p in (.5, .7, .8, .9, .95, .98): print(f"per-digit {p:.2f} -> exact match on 10 digits {p ** 10:.3f}")
```

::more Đọc nhiều chữ hơn với cùng phép tính::

Một phần lợi thế của BPE so với byte chỉ là **chuỗi ngắn hơn**: mỗi phép tính đọc được nhiều chữ hơn. **Token superposition** (TST, [Nous Research 2026](https://nousresearch.com/token-superposition)) đẩy ý đó đi tiếp, chỉ trong lúc huấn luyện:

1. **20–40% số bước đầu**: gom $s$ token liền nhau thành một túi, lấy **trung bình embedding**, và đoán *túi* kế tiếp, không cần thứ tự.
2. **Phần còn lại**: huấn luyện từng token như thường. Model cuối cùng không khác gì model bình thường.

```python
import numpy as np
rng = np.random.default_rng(0); V, d, s = 50, 16, 4; E = rng.normal(size=(V, d)); ids = rng.integers(0, V, (2, 32))    # batch of 2 texts, 32 tokens; bags of 4
bags = ids.reshape(2, -1, s); x = E[bags].mean(2); print("the transformer sees", x.shape, "instead of", E[ids].shape)
z = rng.normal(size=(2, 7, V)); logp = z - np.log(np.exp(z).sum(-1, keepdims=True)); target = bags[:, 1:]                    # one prediction per bag: the next bag, order ignored
loss = -np.take_along_axis(logp, target, -1).mean()
hot = np.zeros((2, 7, V)); np.add.at(hot, (np.arange(2)[:, None, None], np.arange(7)[None, :, None], target), 1 / s)
print(f"mean of {s} ordinary cross-entropies {loss:.4f} = one cross-entropy against a soft target {-(hot * logp).sum(-1).mean():.4f}")
```

Nhóm tác giả báo cáo đạt cùng loss nhanh hơn 2–3 lần theo giờ, đo tới 10B tham số (1B hoạt động). Điều kiện ngầm: phải có **thừa dữ liệu**, vì cùng phép tính nhưng đọc nhiều token hơn. Ngôn ngữ ít dữ liệu như phần lớn tiếng nói trên thế giới thì không hưởng lợi này.

::end::

## Khi huấn luyện

- **Độ chính xác hỗn hợp**: bf16 cho phần lớn; FP8 từ DeepSeek-V3.
- **Siêu tham số**: AdamW hoặc Muon, warmup, cosine hoặc WSD, cắt gradient 1.0.
- **MTP** (dự đoán nhiều token): thêm đầu đoán $t+2$ để tín hiệu học dày hơn, sau dùng làm bản nháp ([[speculative]]).
- **Curriculum ngữ cảnh**: ngắn trước, kéo dài sau.
- **Theo dõi**: chuẩn gradient, loss theo từng nguồn dữ liệu, perplexity trên tập giữ lại.

**Midtraining / continued pretraining**: huấn luyện tiếp trên dữ liệu miền riêng (y, luật, tiếng Việt). Nguy cơ **quên thảm khốc**; trộn lại 10–30% dữ liệu gốc.

::more Khi loss vọt lên: đọc đồ thị thế nào::

Mỗi lần chạy lớn đều có lúc loss nhảy vọt. [Sổ tay của Stas Bekman](https://github.com/stas00/ml-engineering/blob/master/training/instabilities/training-loss-patterns.md), viết từ kinh nghiệm huấn luyện BLOOM và IDEFICS, chia ra ba loại:

| Đồ thị | Thường làm gì |
|---|---|
| Vọt rồi **về ngay** | cứ chạy tiếp |
| Vọt rồi **về chậm** | theo dõi; xem lô dữ liệu quanh đó |
| Vọt rồi **không về hẳn**, hoặc trôi lên | dừng, quay lại checkpoint cũ, bỏ qua đoạn dữ liệu đó, hạ tốc độ học |

- Thủ phạm hay gặp: cụm dữ liệu rác hoặc trộn không đều. Nhưng lô ngay trước cú vọt thường trông bình thường, vì vấn đề đã tích lại từ nhiều bước trước.
- **Loss thấp bất thường sau khi khởi động lại** cũng là lỗi: bộ nạp dữ liệu đang cho model đọc lại phần đã học.
- Nên lưu checkpoint đủ dày, ghi nhật ký mọi can thiệp, và đọc nhật ký công khai của người khác trước khi tự chạy.

::end::

```quiz
Q: Chinchilla sửa kết luận nào của Kaplan?
A: Kaplan ưu tiên tăng kích thước model; Chinchilla cho thấy phải tăng dữ liệu cùng tỉ lệ, khoảng 20 token mỗi tham số.
Q: Vì sao người ta cố ý huấn luyện quá mức so với Chinchilla?
A: Chinchilla chỉ tối ưu chi phí huấn luyện. Model nhỏ học nhiều dữ liệu hơn rẻ hơn khi phục vụ lâu dài.
Q: Vì sao phải khử trùng lặp?
A: Giảm học vẹt, tránh phí tính toán, giảm rò rỉ bộ kiểm tra và dữ liệu cá nhân.
Q: Vì sao độ đo khớp chính xác có thể tạo ảo giác "trỗi dậy"?
A: Nó là lũy thừa của độ chính xác từng bước, nên cải thiện mượt ở từng bước trông như cú nhảy ở kết quả cuối.
```
