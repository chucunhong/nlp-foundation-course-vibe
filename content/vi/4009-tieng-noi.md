---
id: tieng-noi
title: Tiếng nói: nhận dạng, tổng hợp và trò chuyện thời gian thực
part: 4
level: 2
minutes: 40
prereq: da-phuong-thuc hmm-crf
---
Âm thanh là 16.000 số mỗi giây. Chữ là khoảng 3 token mỗi giây. Toàn bộ bài toán tiếng nói là bắc cầu qua khoảng cách đó.

## Từ sóng âm tới đặc trưng

Cắt khung 25 ms, bước 10 ms → biến đổi Fourier → bộ lọc **mel** (dày ở tần số thấp như tai người) → log. Được ảnh 80 × 100 mỗi giây: **log-mel spectrogram**. MFCC là bước nén thêm của thời trước.

```python
import numpy as np
sr = 16000; t = np.arange(sr) / sr; wave = np.sin(2 * np.pi * 440 * t) * (t < .5) + np.sin(2 * np.pi * 1760 * t) * (t >= .5)      # A4, then A6
win, hop, nfft = 400, 160, 512
frames = np.lib.stride_tricks.sliding_window_view(wave, win)[::hop] * np.hanning(win); power = abs(np.fft.rfft(frames, nfft)) ** 2
mel, inv = (lambda f: 2595 * np.log10(1 + f / 700)), (lambda m: 700 * (10 ** (m / 2595) - 1))
edges = inv(np.linspace(mel(0), mel(sr / 2), 82)); freqs = np.fft.rfftfreq(nfft, 1 / sr)
bank = np.maximum(0, np.minimum((freqs - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None], (edges[2:, None] - freqs) / (edges[2:] - edges[1:-1])[:, None]))
logmel = np.log10(power @ bank.T + 1e-10); print("samples", wave.shape, "-> log-mel", logmel.shape)
for k in (10, 80): print(f"frame {k}: loudest mel band centred near {edges[logmel[k].argmax() + 1]:.0f} Hz")
```

::play rvq::

## Ngữ âm trong một trang

- **Âm vị**: đơn vị âm nhỏ nhất làm đổi nghĩa ("ba" khác "ma"). Ghi bằng **IPA**; tiếng Anh máy hay dùng **ARPAbet** (*cat* = K AE T). **G2P** đổi chữ thành âm vị.
- **Nguồn–lọc**: dây thanh rung tạo **F0** (cao độ) cùng các bội số; khoang miệng là bộ lọc, đỉnh cộng hưởng của nó gọi là **formant** (F1, F2…). F0 quyết định giọng cao thấp, F1 và F2 quyết định **nguyên âm**.
- **Thanh điệu** tiếng Việt chủ yếu là **đường đi** của F0 trong âm tiết, cộng chất giọng (hỏi, ngã, nặng). Còn ở tiếng Anh, F0 mang trọng âm và ngữ điệu của câu.
- **Cepstrum**: lấy log phổ rồi biến đổi lần nữa để tách bộ lọc (thay đổi chậm) khỏi F0 (thay đổi nhanh). MFCC giữ phần đầu, tức là giữ nguyên âm và bỏ bớt cao độ, một bất lợi cho ngôn ngữ có thanh điệu.

```python
sr = 16000; t = np.arange(int(.04 * sr)) / sr                                      # one 40 ms frame of a synthetic vowel
def vowel(f0, F1, F2): return sum(np.cos(2 * np.pi * k * f0 * t) * sum(a / (1 + ((k * f0 - F) / 80) ** 2) for F, a in ((F1, 1.), (F2, .6))) for k in range(1, int(4000 / f0)))
def pitch(x, lo=70, hi=400):                                                       # the lag at which the wave looks most like itself
    x = x - x.mean(); lags = np.arange(sr // hi, sr // lo); r = np.array([(x[:-l] * x[l:]).sum() / np.sqrt((x[:-l] ** 2).sum() * (x[l:] ** 2).sum()) for l in lags])
    first = np.where(r > .9 * r.max())[0][0]; return sr / lags[first + r[first:first + 8].argmax()]
for name, f0, F1, F2 in (("ah, low voice", 110, 730, 1090), ("ah, high voice", 220, 730, 1090), ("ee, low voice", 110, 270, 2290)):
    x = vowel(f0, F1, F2); S = np.abs(np.fft.rfft(x * np.hanning(len(x)))); f = np.fft.rfftfreq(len(x), 1 / sr)
    print(f"{name:15s} true F0 {f0}, estimated {pitch(x):5.1f} Hz; energy below 500 Hz: {(S[f < 500] ** 2).sum() / (S ** 2).sum():.0%}")
```

::play vowel::

## Nhận dạng tiếng nói (ASR)

| Thế hệ | Ý | Phát trực tiếp? |
|---|---|---|
| HMM-GMM → HMM-DNN | âm vị + từ điển + LM | được |
| **CTC** (2006) | mỗi khung một ký hiệu hoặc trống ([[seq2seq]]) | được |
| **RNN-T / Transducer** | CTC + mạng đoán theo chữ đã viết | được, chuẩn trên điện thoại |
| **Attention enc–dec** (LAS, Whisper) | dịch âm thanh thành chữ | khó; có thể bịa khi im lặng |
| **LLM nghe được** | encoder âm thanh + LLM | đang phát triển |

**Conformer** = Transformer + tích chập: attention nhìn xa, tích chập bắt chi tiết gần. **wav2vec 2.0, HuBERT**: học không nhãn. Chấm bằng **WER** ([[do-do-phan-loai]]); tiếng Việt nên báo cáo cả lỗi thanh điệu.

## Tổng hợp tiếng nói (TTS)

Ghép mẩu ghi âm → HMM → **WaveNet** (2016) → **Tacotron 2** + vocoder (HiFi-GAN) → **VITS** (đầu cuối) → **LM trên mã âm thanh** (VALL-E 2023: bắt chước giọng từ 3 giây) → flow matching (F5-TTS, CosyVoice). Chấm: **MOS** (người nghe cho điểm 1–5), WER của ASR trên giọng tổng hợp, độ giống người nói.

## Codec nơ-ron: biến âm thanh thành token

**Residual VQ** (SoundStream, EnCodec, Mimi): lượng tử hóa, rồi lượng tử hóa tiếp **phần dư**, nhiều tầng. 8 tầng × 1024 mã × 75 khung/giây = 8 × 10 bit × 75 = **6 kbit/s**.

```python
rng = np.random.default_rng(0); X = rng.normal(size=(3000, 4))
def kmeans(X, k, it=15):
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(it): a = ((X[:, None] - C) ** 2).sum(-1).argmin(1); C = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
    return C
residual = X.copy(); total = 0
for level in range(5):
    C = kmeans(residual, 16); residual = residual - C[((residual[:, None] - C) ** 2).sum(-1).argmin(1)]; total += 4
    print(f"level {level + 1}: {total:2d} bits per vector, error {np.mean(residual ** 2) / np.mean(X ** 2):.3f}")
print("one flat codebook with the same 20 bits would need", 2 ** 20, "entries; five levels need", 5 * 16)
```

::more Một ví dụ mở trọn vẹn: Qwen3-TTS::

**Một ví dụ mở trọn vẹn: Qwen3-TTS** ([2601.15621](https://arxiv.org/abs/2601.15621)). Bài toán khó của TTS thời gian thực là 16 tầng mã cho mỗi khung: sinh lần lượt cả 16 thì chậm. Cách làm: LLM chính chỉ đoán **tầng 0** (mang nghĩa), một khối nhỏ đoán luôn 15 tầng còn lại (chi tiết âm thanh) của khung đó. Với 12,5 khung/giây, LLM chính chỉ cần chạy 12,5 bước cho mỗi giây âm thanh, thay vì $12{,}5\times16=200$. Bộ giải mã là mạng tích chập **chỉ nhìn về trước**, nên phát được ngay từ khung đầu: tác giả báo cáo khoảng 0,1 giây.

Có hai cách bắt chước giọng: tóm giọng mẫu thành **một vector** (nhanh), hoặc đưa cả đoạn mẫu cùng lời chép vào ngữ cảnh (giữ nhịp điệu tốt hơn). Chỉ cần 3 giây mẫu, nên phải xin phép chủ giọng nói, và đừng dùng giọng nói làm mật khẩu.

::end::

## Những việc khác với tiếng nói

| Việc | Câu hỏi | Độ đo |
|---|---|---|
| **VAD** | lúc này có ai nói không? | tỉ lệ bỏ sót, báo nhầm |
| **Từ đánh thức** (wake word) | có phải "Hey …" không? model rất nhỏ, luôn bật | báo nhầm mỗi giờ, ở một mức bỏ sót |
| **Diarization** | ai nói lúc nào? cắt đoạn → embedding giọng (x-vector, ECAPA) → gom cụm | **DER** = (bỏ sót + báo nhầm + nhầm người) ÷ tổng thời gian nói |
| **Xác minh người nói** | có đúng là người này? so cosine với ngưỡng | **EER**: điểm mà tỉ lệ nhận nhầm bằng từ chối nhầm |
| **Ghép LM vào ASR** | chọn câu nghe đúng **và** đọc xuôi | *shallow fusion*: cộng $\lambda\log P_{LM}$ khi beam search; *rescoring*: chấm lại n câu tốt nhất |

**Tính tay DER:** cuộc họp có 600 giây nói; bỏ sót 18, báo nhầm 12, gán nhầm người 30: $60/600=10\%$.

::more DER chưa đủ::

DER chỉ đo *thời gian*, không đo chữ, và rất nhạy với cách người ta đánh dấu khoảng lặng. [Mistral](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) cho thấy chỉ cần gộp hai đoạn liền nhau của cùng một người là DER đẹp hơn, dù model không hề giỏi lên. **cpWER** đo theo chữ: nối mọi lời của từng người, thử **mọi cách ghép** nhãn người nói, lấy WER nhỏ nhất.

```python
import itertools
def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1): prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]
def cpwer(ref, hyp):                                          # both: {speaker: everything this speaker said, in order}
    R, H = [t.split() for t in ref.values()], [t.split() for t in hyp.values()]
    n = max(len(R), len(H)); R += [[]] * (n - len(R)); H += [[]] * (n - len(H))
    return min(sum(edits(r, h) for r, h in zip(R, p)) for p in itertools.permutations(H)) / sum(map(len, R))
ref = {"An": "chào chị em muốn đổi vé", "Bình": "vâng anh cho em xin mã vé ạ"}
print("other labels, same split  :", f"{cpwer(ref, {'S2': 'chào chị em muốn đổi vé', 'S1': 'vâng anh cho em xin mã vé ạ'}):.0%}")
print("one word misheard         :", f"{cpwer(ref, {'S1': 'chào chị em muốn đổi về', 'S2': 'vâng anh cho em xin mã vé ạ'}):.0%}")
print("'đổi vé' to wrong speaker :", f"{cpwer(ref, {'S1': 'chào chị em muốn', 'S2': 'đổi vé vâng anh cho em xin mã vé ạ'}):.0%}")
```

Hai chữ gán nhầm người bị tính bốn lỗi: thừa ở người này, thiếu ở người kia.

::end::

::more Mớm từ khóa::

**Mớm từ khóa** (context biasing): tên thuốc, tên người, tên hãng nghe thôi thì không viết đúng được. Đưa danh sách từ cho model trước khi nghe, ví dụ đặt ngay trong prompt của bộ giải mã. Nhớ đo cả mặt trái: từ trong danh sách bị viết ra dù **không ai nói**.

::end::

::more WER đẹp mà vẫn đi lạc::

[Một nghiên cứu](https://www.together.ai/blog/how-speech-models-fail) cho 78 người đọc tên phố ở San Francisco: 15 model hàng đầu ghi sai trung bình **39%**, và người không nói tiếng Anh từ nhỏ bị sai nhiều hơn 18 điểm. WER tính mọi từ như nhau, nên một tên riêng sai chìm trong hàng trăm từ đúng. Hãy đo riêng **từ quan trọng** (tên, số, địa chỉ) và đo riêng **từng nhóm người nói**. Cách chữa rẻ của họ: dùng TTS đa ngữ đọc tên phố với giọng nước ngoài để tạo chưa tới 1.000 mẫu luyện, giảm lỗi tới 60%.

::end::

::more Chấm điểm theo giọng::

Model nghe trực tiếp âm thanh có thể chép lời đúng mà vẫn đánh giá người nói bất công. [Srivastava 2026](https://arxiv.org/abs/2612.35377) (giải Outstanding EMNLP) thử sáu model với năm nhóm giọng tiếng Anh: vài model cho giọng Trung Quốc và Nigeria điểm trình bày thấp hơn, **bất kể nội dung**. Ở ba model phổ biến, giọng càng xa giọng Mỹ thì điểm càng thấp. Trước khi dùng để phỏng vấn hay chấm thi nói, hãy cho **cùng một nội dung** đọc bằng nhiều giọng rồi so điểm.

::end::

## Trợ lý giọng nói

**Nối tầng**: VAD → ASR → LLM → TTS. Dễ sửa từng khối, tận dụng LLM mạnh, nhưng mất ngữ điệu và cộng dồn độ trễ. **Đầu cuối**: model nghe và nói bằng token âm thanh (GPT-4o, Moshi, Qwen-Omni). **Full-duplex**: vừa nghe vừa nói, xử lý chen ngang và "ừ, vâng".

**Ngân sách độ trễ:** người nói chuyện chờ nhau khoảng 200 ms. Nối tầng: phát hiện hết câu 200–500 ms + ASR 100 + token đầu của LLM 300 + TTS 150 ≈ 0,8–1 giây. Cách giảm: chạy gối nhau theo dòng, đoán trước lúc hết câu, câu đệm.

> **An toàn:** nhân bản giọng chỉ cần vài giây mẫu. Luôn có sự đồng ý, đánh dấu âm thanh tổng hợp, và đừng dùng giọng nói làm mật khẩu.

```quiz
Q: Vì sao dùng thang mel?
A: Nó chia tần số mịn ở vùng thấp và thô ở vùng cao, giống độ nhạy của tai người.
Q: Residual VQ hơn một codebook lớn ở đâu?
A: Mỗi tầng chỉ mã hóa phần dư nên vài codebook nhỏ đạt số tổ hợp khổng lồ mà không phải lưu và học hàng triệu mã.
Q: Nêu đánh đổi giữa trợ lý nối tầng và đầu cuối.
A: Nối tầng dễ kiểm soát và dùng được LLM mạnh nhưng mất ngữ điệu, trễ cộng dồn; đầu cuối tự nhiên hơn nhưng khó sửa và khó kiểm tra.
```
