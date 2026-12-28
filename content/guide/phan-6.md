=== giai-ma
--- vi
? Model đưa ra bảng xác suất. Chọn từ nào để viết?
< Cả phần 5 là dạy model. Từ đây ta dùng nó, và mọi thứ bắt đầu từ bảng xác suất ở phần 0.
Model vừa đọc "Con mèo không ăn vì nó" và nói: no 50%, mệt 25%, ốm 12%… Việc chọn là của ta, không phải của model.

::fig cat-duoi::

- **Greedy**: luôn lấy từ cao nhất. Ổn định, hợp với trích xuất dữ liệu. Nhưng viết truyện thì nhạt và hay lặp.
- **Bốc thăm theo xác suất**: tự nhiên hơn. Nhưng từ điển có hàng chục nghìn từ vô lý, mỗi từ một chút xác suất. Cộng lại không nhỏ, nên thỉnh thoảng sẽ bốc phải một từ vô lý, rồi model viết tiếp theo hướng sai.
- **Top-p**: bỏ phần đuôi trước khi bốc. Chỉ giữ các từ đầu bảng cho tới khi đủ, ví dụ, 85%.
- **Nhiệt độ (temperature)**: chỉnh độ táo bạo. Thấp thì dồn về từ dẫn đầu, cao thì các từ gần bằng nhau.

Mẹo thực tế: việc cần chính xác thì nhiệt độ thấp, việc cần ý tưởng thì cao hơn. Và nếu cần đầu ra là JSON, đừng chỉ dặn. Hãy dùng **giải mã có ràng buộc**: ở mỗi bước, chặn hẳn những từ làm hỏng cú pháp.
* Model chỉ đưa xác suất; thuật toán giải mã quyết định chọn từ nào.
* Nhiệt độ chỉnh độ táo bạo; top-p cắt bỏ phần đuôi vô lý.
* Cần đúng định dạng thì chặn từ sai ngay lúc sinh, đừng chỉ dặn trong prompt.
> Mỗi từ là một lượt chạy cả model. Vậy câu trả lời 500 từ là 500 lượt. Vì sao nó vẫn đủ nhanh, và chỗ nào đang chậm?
--- en
? The model gives a table of probabilities. Which word do we write?
< All of part 5 was about teaching the model. From here we use it, starting from the probability table of part 0.
The model has read "The cat did not eat because it was" and says: full 50%, tired 25%, sick 12%… Choosing is our job, not the model's.

::fig cat-duoi::

- **Greedy**: always the top word. Stable, good for extracting data. For stories it is dull and repetitive.
- **Draw by probability**: more natural. But the vocabulary holds tens of thousands of absurd words, each with a sliver of probability. Together they add up, so now and then one is drawn, and the model carries on in the wrong direction.
- **Top-p**: cut the tail before drawing. Keep only the top words until they cover, say, 85%.
- **Temperature**: sets how daring we are. Low concentrates on the leader, high makes words nearly equal.

A practical rule: low temperature for accuracy, higher for ideas. And if the output must be JSON, do not merely ask. Use **constrained decoding**: at each step, block the words that would break the syntax.
* The model only gives probabilities; the decoding algorithm picks the word.
* Temperature sets daring; top-p cuts off the absurd tail.
* When format matters, block wrong words during generation instead of only asking in the prompt.
> Every word takes one run of the whole model, so a 500-word answer takes 500 runs. Why is it still fast enough, and where is it slow?

=== kv-cache
--- vi
? Vì sao chữ đầu tiên hiện chậm, còn các chữ sau chạy đều?
< Bài trước chọn từng từ một. Bài này nhìn vào chi phí của mỗi lần chọn.
Bạn dán một tài liệu 50 trang vào chat rồi hỏi. Im lặng vài giây, sau đó chữ chạy đều. Đó là hai pha khác hẳn nhau:

::fig hai-pha::

1. **Đọc đề (prefill)**: model có sẵn toàn bộ đề nên xử lý mọi token cùng lúc. Việc rất nhiều nhưng GPU làm song song. Giới hạn là **sức tính**.
2. **Viết (decode)**: phải xong từ này mới biết từ sau. Mỗi lượt tính rất ít, nhưng phải đọc toàn bộ trọng số và kho K, V ra khỏi bộ nhớ. Giới hạn là **tốc độ đọc bộ nhớ**.

**KV cache** (đã gặp ở bài GQA) là lý do pha hai không quá chậm: K và V của các từ cũ đã cất sẵn, chỉ cần tính cho từ mới.

Cache còn cho một mẹo tiết kiệm lớn. Nếu 1.000 người cùng dùng một đoạn hướng dẫn dài ở đầu prompt, máy chỉ cần đọc nó một lần rồi dùng lại. Đó là **cache tiền tố**. Quy tắc rút ra: đặt phần cố định lên đầu, phần thay đổi xuống cuối.

Khi phục vụ nhiều người, máy ghép các yêu cầu lại và cho người mới vào ngay khi có chỗ trống. Đó là **gộp lô liên tục**.
* Prefill xử lý cả đề song song, nghẽn ở sức tính; decode từng token, nghẽn ở tốc độ đọc bộ nhớ.
* KV cache cất K, V của token cũ nên mỗi bước chỉ tính cho token mới.
* Đặt phần cố định ở đầu prompt để dùng lại được cache.
> Nếu chỗ nghẽn là đọc trọng số ra khỏi bộ nhớ, thì cách nhanh nhất là làm cho trọng số nhỏ lại.
--- en
? Why does the first word take so long, while the rest flow steadily?
< The previous lesson picked words one at a time. This one looks at what each pick costs.
You paste a 50-page document into a chat and ask a question. A few silent seconds, then the text flows. These are two very different phases:

::fig hai-pha::

1. **Reading the prompt (prefill)**: the whole prompt is available, so all tokens are processed at once. It is a lot of work, but the GPU does it in parallel. The limit is **compute**.
2. **Writing (decode)**: each word must be finished before the next can start. There is little to compute per step, but all weights and the K, V store must be read from memory. The limit is **memory speed**.

The **KV cache** (met in the GQA lesson) is why phase two is not hopeless: K and V of earlier words are already stored, so only the new word is computed.

The cache allows another big saving. If 1,000 people share the same long instructions at the start of the prompt, the machine can read them once and reuse them. That is **prefix caching**. The rule that follows: fixed content first, changing content last.

When serving many people, the server merges requests and lets a new one in as soon as there is room. That is **continuous batching**.
* Prefill processes the prompt in parallel and is limited by compute; decode goes token by token and is limited by memory speed.
* The KV cache stores K, V of earlier tokens, so each step computes only the new one.
* Put fixed content at the start of the prompt so the cache can be reused.
> If the bottleneck is reading weights from memory, the direct fix is to make the weights smaller.

=== luong-tu
--- vi
? Lưu trọng số bằng ít bit hơn thì model có hỏng không?
< Bài trước cho thấy khi viết, model chậm vì phải đọc trọng số ra khỏi bộ nhớ. Trọng số nhỏ hơn thì đọc nhanh hơn.
Giá 19.985 đồng, bạn nói "hai mươi nghìn". Sai một chút, nhưng nhớ dễ hơn nhiều. **Lượng tử hóa** làm vậy với hàng tỷ trọng số: thay vì số chính xác 16 bit, chỉ cho phép một số ít giá trị và làm tròn về giá trị gần nhất.

::fig lam-tron::

Bớt mỗi bit thì số vạch giảm một nửa. Với 4 bit, model nhỏ đi bốn lần so với 16 bit, và thường chất lượng giảm rất ít. Xuống 2 bit thì sai số bắt đầu thấy rõ.

Khó khăn chính là **vài số quá lớn**. Hãy đo chiều cao cả lớp, trong đó có một người cao 10 mét. Muốn thước đo được người đó thì các vạch phải thưa ra, và mọi người còn lại bị làm tròn về cùng một chiều cao. Các phương pháp nổi tiếng là các cách xử lý chuyện này:

- **GPTQ**: làm tròn xong một phần thì chỉnh phần còn lại để bù sai.
- **AWQ**: tìm các trọng số quan trọng và bảo vệ chúng.
- **Xoay ma trận**: trộn các số để không còn số nào quá lớn.

Muốn chạy LLM trên laptop, bạn gần như chắc chắn sẽ dùng bản lượng tử hóa.
* Lượng tử hóa làm tròn trọng số về ít giá trị hơn; 4 bit thường là điểm cân bằng tốt.
* Model nhỏ hơn thì viết nhanh hơn, vì decode nghẽn ở việc đọc bộ nhớ.
* Vài giá trị quá lớn làm hỏng thước đo; GPTQ, AWQ và xoay ma trận là cách xử lý.
> Còn một cách tăng tốc nữa, không đụng tới trọng số: để một model nhỏ viết nháp, model lớn chỉ kiểm tra.
--- en
? If weights are stored with fewer bits, does the model break?
< The previous lesson showed that writing is slow because weights must be read from memory. Smaller weights are read faster.
A price is $19.98 and you say "twenty dollars". Slightly wrong, much easier to remember. **Quantization** does this to billions of weights: instead of precise 16-bit numbers, allow only a few values and round to the nearest.

::fig lam-tron::

Each bit removed halves the number of marks. At 4 bits the model is four times smaller than at 16, usually with little loss of quality. At 2 bits the errors become obvious.

The main difficulty is **a few very large numbers**. Measure the height of a class in which one person is 10 metres tall. For the ruler to cover that person the marks must be far apart, and everyone else is rounded to the same height. The well-known methods are ways of handling this:

- **GPTQ**: after rounding one part, adjust the rest to compensate.
- **AWQ**: find the important weights and protect them.
- **Rotation**: mix the numbers so that none is too large.

If you want to run an LLM on a laptop, you will almost certainly use a quantized version.
* Quantization rounds weights to fewer values; 4 bits is often a good balance.
* Smaller models write faster, since decode is limited by reading memory.
* A few huge values spoil the ruler; GPTQ, AWQ and rotation are ways to handle them.
> One more speed-up leaves the weights alone: let a small model write a draft and have the large one only check it.

=== speculative
--- vi
? Làm sao viết nhanh hơn mà kết quả vẫn y như model lớn?
< Lượng tử hóa làm nhanh bằng cách chấp nhận sai một chút. Cách này nhanh hơn mà không đổi chất lượng.
Một giám đốc và một thư ký. Giám đốc viết từng từ thì chậm. Thay vào đó, thư ký viết nháp trước vài từ, giám đốc liếc qua cả đoạn một lần: đúng ý thì giữ, tới chỗ sai thì sửa và bảo thư ký viết tiếp từ đó.

::fig viet-nhap::

Vì sao giám đốc kiểm tra bốn từ nhanh hơn viết bốn từ? Nhớ lại bài KV cache: khi viết, chỗ chậm là đọc trọng số ra khỏi bộ nhớ, không phải tính toán. Kiểm tra bốn từ **chỉ cần đọc trọng số một lần**. Đọc đề thì song song được, viết thì không. Ta vừa biến việc viết thành việc đọc.

Điểm hay nhất: có một quy tắc chấp nhận và từ chối làm cho kết quả có phân phối **giống hệt** như khi model lớn tự viết. Không phải "gần giống".

Khi nào có lợi? Khi thư ký đoán đúng nhiều, như viết code hoặc văn bản theo khuôn. Nếu thư ký đoán sai suốt thì chỉ tốn công. Nhiều hệ hiện đại gắn luôn "thư ký" vào trong model lớn (Medusa, EAGLE, MTP) thay vì dùng model riêng.
* Model nhỏ viết nháp vài token, model lớn kiểm tra tất cả trong một lượt.
* Quy tắc chấp nhận bảo đảm phân phối kết quả đúng bằng của model lớn.
* Có lợi khi bản nháp thường đúng và máy còn dư sức tính.
> Model đã nhanh và rẻ. Nhưng hỏi về chính sách nghỉ phép của công ty bạn thì nó không biết. Phần 7 đưa kiến thức bên ngoài vào.
--- en
? How do we write faster and still get exactly what the large model would give?
< Quantization gains speed by accepting small errors. This method is faster without changing quality.
Picture a director and an assistant. The director writes slowly, word by word. Instead, the assistant drafts a few words ahead, and the director glances over them once: keep what is right, fix the first mistake, and let the assistant continue from there.

::fig viet-nhap::

Why is checking four words faster than writing four? Recall the KV cache lesson: when writing, the slow part is reading the weights from memory, not computing. Checking four words needs **only one read of the weights**. Reading can be done in parallel, writing cannot. We have just turned writing into reading.

The best part: a rule for accepting and rejecting makes the output follow **exactly** the same distribution as if the large model had written alone. Not "almost".

When does it pay? When the assistant often guesses right, as in code or formulaic text. If it is usually wrong, the effort is wasted. Many modern systems build the assistant into the large model itself (Medusa, EAGLE, MTP) instead of using a separate one.
* A small model drafts a few tokens; the large one checks them all in one pass.
* The acceptance rule guarantees the same output distribution as the large model.
* It pays when drafts are usually right and there is spare compute.
> The model is now fast and cheap. But ask about your company's leave policy and it does not know. Part 7 brings in outside knowledge.
