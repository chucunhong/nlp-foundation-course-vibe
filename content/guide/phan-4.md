=== attention-hieu-qua
--- vi
? Vì sao LLM ngốn bộ nhớ khi trò chuyện dài, và làm sao giảm?
< Mini-GPT chạy lại cả câu cho mỗi từ mới. Để khỏi tính lại, model thật lưu K và V của mọi từ cũ. Kho lưu đó trở thành vấn đề mới.
Khi viết từ thứ 1.000, model cần so nó với 999 từ trước. Key và value của chúng không đổi, nên ta cất lại dùng tiếp. Kho này gọi là **KV cache**.

Kho phình rất nhanh: mỗi token, ở mỗi lớp, mỗi đầu đều phải lưu một bộ. Với cuộc trò chuyện dài, nó có thể chiếm nhiều bộ nhớ hơn cả phần còn lại. Và chỗ chậm là **đọc kho đó ra**, không phải làm phép nhân.

Cách giảm tự nhiên nhất: nhiều đầu hỏi dùng chung một bộ K, V.

::fig chia-kv::

Hãy nghĩ tới một văn phòng 8 nhân viên. MHA là mỗi người một tủ hồ sơ riêng. MQA là cả phòng chung một tủ, gọn nhưng hồ sơ sơ sài. **GQA** là mỗi nhóm 4 người một tủ, và đây là lựa chọn rất phổ biến.

**MLA** của DeepSeek nghĩ khác: giữ đủ hồ sơ, nhưng nén lại trước khi cất và bung ra khi cần. Đây là ý "hạng thấp" ở bài đại số.
* KV cache lưu key và value của các từ cũ để khỏi tính lại, và nó lớn dần theo độ dài.
* GQA cho nhiều đầu query dùng chung một bộ K, V; MQA là trường hợp chỉ còn một bộ.
* MLA nén K, V xuống vector nhỏ trước khi lưu.
> Mỗi từ giờ tốn ít chỗ hơn. Nhưng ta vẫn nhìn lại mọi từ cũ. Có cần nhìn hết không?
--- en
? Why do LLMs eat memory in long chats, and how do we reduce it?
< Mini-GPT reran the whole sentence for every new word. Real models store the K and V of all earlier words instead. That store becomes the new problem.
To write word 1,000, the model compares it with the 999 before it. Their keys and values do not change, so we keep them for reuse. This store is the **KV cache**.

It grows quickly: every token needs an entry in every layer and every head. In a long chat it can take more memory than everything else. And the slow part is **reading that store**, not the multiplication.

The most natural saving: let several query heads share one set of K, V.

::fig chia-kv::

Think of an office with 8 people. MHA gives everyone a private filing cabinet. MQA has one cabinet for the whole office: compact, but the files are thin. **GQA** has one cabinet per group of 4, and is a very common choice.

**MLA** from DeepSeek thinks differently: keep full files, but compress them before storing and unpack when needed. This is the "low rank" idea from the linear algebra lesson.
* The KV cache stores the keys and values of earlier words to avoid recomputation, and grows with length.
* GQA lets several query heads share one K, V set; MQA is the case with a single set.
* MLA compresses K, V into a small vector before storing.
> Each word now takes less room. But we still look back at every one of them. Do we need to?

=== sparse-attention
--- vi
? Có cần nhìn lại mọi từ cũ không, hay chỉ vài từ đáng nhìn?
< Bài trước làm cho mỗi từ được lưu nhỏ lại. Bài này giảm số từ phải nhìn.
Đang đọc trang 300 của một cuốn tiểu thuyết, bạn không đọc lại cả 299 trang trước cho mỗi câu mới. Bạn nhớ vài câu vừa đọc, và khi cần thì lật đúng tới trang có chi tiết liên quan. Attention thưa bắt chước điều đó.

::fig nhin-thua::

- **Đầy đủ**: mọi từ nhìn mọi từ trước. Độ dài tăng gấp đôi thì việc tăng gấp bốn.
- **Cửa sổ trượt**: chỉ nhìn vài nghìn từ gần nhất. Rẻ, và chồng nhiều lớp thì tin tức vẫn truyền đi xa được, nhưng chi tiết ở xa dễ mất. Vì vậy nhiều model xen kẽ: vài lớp cửa sổ rồi một lớp đầy đủ.
- **Chọn lọc**: một bộ lọc nhỏ và rẻ chấm điểm sơ bộ mọi từ cũ, giữ lại một số lượng cố định các từ đáng nhìn, rồi attention chính chỉ làm việc với chúng. **DSA** của DeepSeek đi theo hướng này.

Điểm mấu chốt của cách thứ ba: chỗ nhìn được **chọn theo nội dung**, không theo khoảng cách. Một chi tiết ở trang 3 vẫn được tìm thấy khi đang ở trang 300.
* Attention đầy đủ có chi phí tăng theo bình phương độ dài.
* Cửa sổ trượt chọn theo khoảng cách; attention thưa kiểu DSA chọn theo nội dung.
* Nhiều model xen lớp rẻ với lớp đầy đủ để giữ được chi tiết ở xa.
> Vẫn phải lưu mọi từ cũ để còn chọn. Nếu bỏ hẳn kho đó, thay bằng một bản tóm tắt có kích thước cố định thì sao?
--- en
? Must we look back at every earlier word, or only at a few that matter?
< The previous lesson made each stored word smaller. This one reduces how many words we look at.
On page 300 of a novel, you do not reread the previous 299 pages for each new sentence. You remember the last few lines and, when needed, turn to the one page with the relevant detail. Sparse attention imitates this.

::fig nhin-thua::

- **Full**: every word looks at all earlier words. Double the length and the work quadruples.
- **Sliding window**: look only at the nearest few thousand words. Cheap, and across many layers news can still travel far, but distant details are easily lost. So many models interleave: several window layers, then one full layer.
- **Selected**: a small, cheap filter gives every earlier word a rough score and keeps a fixed number worth reading; the main attention works only with those. DeepSeek's **DSA** goes this way.

The key point of the third: what to look at is **chosen by content**, not by distance. A detail from page 3 is still found on page 300.
* Full attention costs grow with the square of the length.
* A sliding window chooses by distance; DSA-style sparse attention chooses by content.
* Many models mix cheap layers with full ones to keep distant details.
> We still store every earlier word in order to choose among them. What if we dropped that store and kept a summary of fixed size?

=== tuyen-tinh
--- vi
? Có thể nhớ cả cuốn sách trong một bộ nhớ có kích thước cố định không?
< Attention thưa nhìn ít hơn nhưng vẫn lưu hết. Bài này bỏ luôn việc lưu hết.
Hai cách ghi chép khi nghe giảng:

- **Cuốn sổ**: ghi mọi câu. Tra lại chính xác, nhưng sổ dày mãi và lật ngày càng lâu. Đó là attention.
- **Tấm bảng**: chỉ có một mặt bảng, muốn viết thêm thì phải xóa bớt. Luôn gọn và nhanh, nhưng chi tiết cũ nhòe đi. Đó là attention tuyến tính và **Mamba**.

::fig so-hay-bang::

Bạn có thấy quen không? "Tấm bảng" chính là trạng thái ẩn của RNN ở phần 2. Ý cũ quay lại, nhưng sửa được hai điểm yếu: huấn luyện song song được, và có cổng học được để quyết định xóa gì, giữ gì, như LSTM.

Vì sao gọi là tuyến tính? Vì mỗi từ mới tốn một lượng việc như nhau, dù câu đã dài bao nhiêu. Tổng chi phí tăng theo độ dài, không theo bình phương.

Điểm yếu là tra cứu chính xác: hỏi lại một số điện thoại nhắc cách đây 100.000 từ thì tấm bảng dễ quên. Vì vậy nhiều model hiện nay là **lai**: phần lớn lớp dùng bảng cho rẻ, xen vài lớp dùng sổ để tra cứu.
* Attention tuyến tính và Mamba nén quá khứ vào một trạng thái có kích thước cố định.
* Đây là ý của RNN quay lại, nhưng huấn luyện song song được.
* Model lai xen vài lớp attention đầy đủ để giữ khả năng tra cứu chính xác.
> Ba bài vừa rồi làm rẻ phần "họp". Còn phần "ngồi nghĩ một mình", tức FFN, chiếm phần lớn tham số. Làm sao để có thật nhiều kiến thức mà không phải dùng hết mỗi lần?
--- en
? Can a whole book be remembered in a memory of fixed size?
< Sparse attention looks at less but still stores everything. This lesson stops storing everything.
Two ways of taking notes in a lecture:

- **A notebook**: write down every sentence. Look-ups are exact, but the notebook grows and takes ever longer to flip through. That is attention.
- **A board**: there is only one surface, so to write more you must erase something. Always compact and fast, but old details blur. That is linear attention and **Mamba**.

::fig so-hay-bang::

Does this look familiar? The "board" is the hidden state of the RNN from part 2. The old idea returns with two weaknesses repaired: it can be trained in parallel, and it has learned gates that decide what to erase and what to keep, like an LSTM.

Why "linear"? Because each new word takes the same amount of work however long the text already is. Total cost grows with the length, not with its square.

The weak point is exact look-up: ask for a phone number mentioned 100,000 words ago and the board has probably lost it. So many current models are **hybrids**: mostly board layers for economy, with a few notebook layers for look-ups.
* Linear attention and Mamba compress the past into a state of fixed size.
* This is the RNN idea again, but trainable in parallel.
* Hybrids mix in a few full attention layers to keep exact look-up.
> The last three lessons made "meeting" cheaper. But "thinking alone", the FFN, holds most of the parameters. How can we own a lot of knowledge without using all of it every time?

=== moe
--- vi
? Làm sao có model rất lớn mà mỗi từ vẫn rẻ?
< Ba bài trước giảm chi phí attention. Bài này nhắm vào FFN, nơi chứa phần lớn tham số.
Một bệnh viện có 200 bác sĩ, nhưng bạn đau răng thì chỉ gặp nha sĩ, có thể thêm một bác sĩ nữa. Bệnh viện biết rất nhiều, mà mỗi lượt khám vẫn rẻ. **Mixture of Experts (MoE)** thay một FFN lớn bằng nhiều FFN nhỏ gọi là chuyên gia, cộng một **bộ định tuyến** như quầy lễ tân.

::fig bo-dinh-tuyen::

Vì vậy khi đọc tên model bạn sẽ thấy hai con số, ví dụ "30B-A3B": tổng 30 tỷ tham số, nhưng mỗi token chỉ dùng khoảng 3 tỷ. Con số đầu quyết định cần **bao nhiêu bộ nhớ**, con số sau quyết định **tốc độ**.

Lưu ý: "chuyên gia" không chia theo môn như toán hay văn. Model tự chia việc, và cách chia thường khó đặt tên.

Khó khăn chính là **cân bằng tải**. Nếu lễ tân cứ gửi mọi người tới một bác sĩ giỏi, người đó quá tải và học ngày càng giỏi hơn, còn các bác sĩ khác không bao giờ được học. Vì vậy khi huấn luyện phải có cách giữ cho việc chia đều hơn.
* MoE có nhiều chuyên gia nhưng mỗi token chỉ dùng vài chuyên gia do bộ định tuyến chọn.
* Tổng tham số quyết định bộ nhớ; tham số kích hoạt quyết định tốc độ.
* Phải cân bằng tải, nếu không một vài chuyên gia chiếm hết việc.
> Model đã lớn mà vẫn rẻ. Nhưng tới giờ nó chỉ đọc chữ. Làm sao đưa ảnh và âm thanh vào cùng một Transformer?
--- en
? How can a model be huge and still cheap for each word?
< The last three lessons reduced the cost of attention. This one targets the FFN, where most parameters live.
A hospital has 200 doctors, but with a toothache you see only the dentist, perhaps one more. The hospital knows a great deal, yet each visit stays cheap. **Mixture of Experts (MoE)** replaces one large FFN with many small ones, called experts, plus a **router** that works like the reception desk.

::fig bo-dinh-tuyen::

That is why model names show two numbers, such as "30B-A3B": 30 billion parameters in total, but only about 3 billion used per token. The first sets how much **memory** you need, the second sets the **speed**.

Note that experts are not divided by subject such as maths or literature. The model divides the work by itself, usually in ways that are hard to name.

The main difficulty is **load balancing**. If reception keeps sending everyone to one good doctor, that doctor is overloaded and keeps improving, while the others never learn. So training needs a way to spread the work more evenly.
* MoE has many experts, but each token uses only a few chosen by the router.
* Total parameters set the memory; active parameters set the speed.
* Loads must be balanced, or a few experts take all the work.
> The model is now large and still cheap. But so far it only reads text. How do images and sound get into the same Transformer?

=== da-phuong-thuc
--- vi
? Làm sao để một model đọc chữ có thể xem ảnh và nghe tiếng?
< Tới giờ mọi đầu vào đều là token chữ. Nhưng bên trong, Transformer chỉ thấy vector, không quan tâm vector đó từ đâu ra.
Đó chính là chìa khóa. Nếu biến được một tấm ảnh thành dãy vector, Transformer sẽ xử lý nó như xử lý một câu.

::fig manh-anh::

1. **Cắt ảnh thành ô vuông**, ví dụ 16×16 điểm ảnh mỗi ô. Mỗi ô đóng vai một "từ".
2. **Bộ mã hóa ảnh** (thường là ViT) biến mỗi ô thành vector có nghĩa: tai mèo, nền nhà, ánh sáng.
3. **Một lớp nối** đưa các vector đó về cùng kích thước với vector chữ.
4. Đặt token ảnh cạnh token chữ, rồi cho LLM viết tiếp như thường.

Làm sao bộ mã hóa ảnh biết nghĩa? **CLIP** dạy bằng hàng trăm triệu cặp ảnh và chú thích: kéo vector của ảnh con mèo lại gần vector của câu "a photo of a cat", đẩy ra xa các câu khác. Ý này giống word2vec: những thứ đi cùng nhau thì ở gần nhau.

**Âm thanh** cũng vậy: cắt thành từng đoạn ngắn vài chục mili giây, mỗi đoạn thành vector.
* Transformer chỉ thấy dãy vector, nên thứ gì cắt được thành mảnh và đổi ra vector đều dùng được.
* CLIP học bằng cách kéo ảnh và chú thích đúng lại gần, đẩy cặp sai ra xa.
* Ảnh lớn tốn nhiều token, nên độ phân giải ảnh hưởng thẳng tới chi phí.
> Bạn đã có đủ các mảnh của model hiện đại. Bài sau gom chúng thành bảy câu hỏi để đọc bất kỳ model mới nào trong vài phút.
--- en
? How can a model that reads text also see pictures and hear sound?
< So far every input was a text token. But inside, a Transformer sees only vectors and does not care where they came from.
That is the key. If a picture can be turned into a row of vectors, the Transformer handles it like a sentence.

::fig manh-anh::

1. **Cut the image into squares**, for example 16×16 pixels each. Each square plays the role of a word.
2. An **image encoder** (usually a ViT) turns each square into a meaningful vector: cat ear, floor, light.
3. A **connecting layer** gives these vectors the same size as text vectors.
4. Put image tokens beside text tokens and let the LLM keep writing as usual.

How does the image encoder learn meaning? **CLIP** teaches it with hundreds of millions of pictures and captions: pull the vector of a cat picture toward the vector of "a photo of a cat" and push it away from other captions. The idea resembles word2vec: things that go together end up close together.

**Sound** works the same way: cut it into slices of a few dozen milliseconds, each becoming a vector.
* A Transformer sees only rows of vectors, so anything that can be cut into pieces and turned into vectors will do.
* CLIP learns by pulling matching image–caption pairs together and pushing wrong pairs apart.
* Large images take many tokens, so resolution directly affects cost.
> You now have all the pieces of a modern model. The next lesson sorts them into seven questions for reading any new model in a few minutes.

=== doc-kien-truc
--- vi
? Khi một model mới ra mắt, làm sao hiểu nó trong năm phút?
< Phần 4 cho bạn nhiều bộ phận thay thế: GQA, MLA, attention thưa, tuyến tính, MoE. Bài này xếp chúng vào một khung duy nhất.
Mỗi tuần đều có model mới với tên gọi lạ. Nhưng khi mở ra, chúng vẫn là khung GPT ở phần 3, chỉ thay vài linh kiện. Giống xem một chiếc xe mới: bạn không học lại từ đầu, chỉ hỏi động cơ gì, hộp số gì, mấy chỗ ngồi.

::fig bay-cau-hoi::

Hỏi lần lượt bảy câu:

1. **Ai thấy ai?** Kiểu GPT, BERT hay T5.
2. **Trộn các từ bằng gì?** GQA, MLA, thưa, tuyến tính, hay lai.
3. **Biết vị trí nhờ đâu?** Thường là RoPE.
4. **FFN đặc hay nhiều chuyên gia?** Nếu MoE thì tổng bao nhiêu, kích hoạt bao nhiêu.
5. **Các lớp nối nhau thế nào?** Thường là residual chuẩn.
6. **Sinh chữ ra sao?** Từng token, đoán trước nhiều token, hay khuếch tán.
7. **Huấn luyện gì thêm?** Bản gốc, bản nghe lời, hay bản suy luận.

Phần lớn câu trả lời nằm trong một tệp nhỏ tên `config.json` đi kèm model. Playground của bài cho bạn dán tệp đó vào và đọc ra kiến trúc.
* Hầu hết model mới là khung GPT quen thuộc với một hai linh kiện được thay.
* Bảy câu hỏi: ai thấy ai, trộn, vị trí, FFN, nối lớp, sinh chữ, huấn luyện thêm.
* Tệp config.json trả lời được phần lớn câu hỏi về kiến trúc.
> Câu số 7 còn bỏ ngỏ. Một model vừa dựng xong chỉ là các con số ngẫu nhiên. Phần 5 kể nó trở thành trợ lý biết việc như thế nào.
--- en
? When a new model comes out, how do we understand it in five minutes?
< Part 4 gave you many replacement parts: GQA, MLA, sparse and linear attention, MoE. This lesson puts them into one frame.
New models with odd names appear every week. Open one, and it is still the GPT skeleton of part 3 with a few parts swapped. It is like looking at a new car: you do not start from zero, you ask which engine, which gearbox, how many seats.

::fig bay-cau-hoi::

Ask seven questions in turn:

1. **Who sees whom?** GPT, BERT or T5 style.
2. **How are words mixed?** GQA, MLA, sparse, linear, or hybrid.
3. **How is position known?** Usually RoPE.
4. **Is the FFN dense or made of experts?** If MoE, how many parameters in total and how many active.
5. **How do layers connect?** Usually standard residuals.
6. **How does text come out?** Token by token, several at once, or by diffusion.
7. **What training followed?** Base, instruction-following, or reasoning version.

Most answers sit in a small file called `config.json` that ships with the model. The playground lets you paste one and read off the architecture.
* Most new models are the familiar GPT skeleton with one or two parts replaced.
* Seven questions: who sees whom, mixing, position, FFN, layer links, generation, further training.
* The config.json file answers most questions about architecture.
> Question 7 is still open. A freshly built model is nothing but random numbers. Part 5 tells how it becomes a useful assistant.
