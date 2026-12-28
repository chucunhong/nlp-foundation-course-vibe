=== self-attention
--- vi
? Làm sao để "nó" tự tìm ra "mèo" chỉ trong một bước?
< Ở seq2seq, decoder nhìn sang câu nguồn. Ở đây các từ trong cùng một câu nhìn lẫn nhau, và không còn RNN nữa.
Đọc tới "nó", bạn liếc ngược lên và dừng ở "mèo". Self-attention cho mọi từ trong câu làm việc đó, tất cả cùng lúc.

::fig no-la-ai::

Để làm được, mỗi từ mang theo ba vector, giống ba vai:

- **Query (Q)**: điều tôi đang tìm. "Nó" tìm một con vật được nhắc phía trước.
- **Key (K)**: tấm biển tôi đưa ra cho người khác đọc. "Mèo" ghi: tôi là con vật, làm chủ ngữ.
- **Value (V)**: nội dung tôi trao nếu được chọn.

::fig ba-vai::

Độ khớp giữa query và key là **tích vô hướng** đã học ở phần 0. Softmax đổi điểm thành phần trăm. Vector mới của "nó" là trung bình các value theo phần trăm đó, nên nó mang theo nghĩa của "mèo".

Các vai Q, K, V không do ai gán. Chúng là kết quả của ba ma trận mà model tự học, và hình trên chỉ diễn đạt bằng lời cho dễ hiểu.

Vì sao có **nhiều đầu**? Vì một từ cần hỏi nhiều câu cùng lúc: "nó là ai?", "động từ của tôi đâu?", "có phủ định không?". Mỗi đầu lo một loại câu hỏi.

Khi viết văn bản, model chưa có các từ phía sau, nên ta che chúng đi bằng **mặt nạ nhân quả**.
* Query là điều cần tìm, key là biển hiệu, value là nội dung được trao.
* Attention là trung bình có trọng số: chấm điểm bằng tích vô hướng, softmax, rồi trộn value.
* Mọi từ nhìn nhau trực tiếp và song song; cái giá là chi phí tăng theo bình phương độ dài.
> Có một lỗ hổng: attention chỉ so nội dung nên không biết từ nào đứng trước. "Mèo cắn chó" và "chó cắn mèo" với nó là như nhau.
--- en
? How can "it" find "cat" by itself, in a single step?
< In seq2seq the decoder looked at the source sentence. Here the words of one sentence look at each other, and the RNN is gone.
When you reach "it", your eyes jump back and stop at "cat". Self-attention lets every word in the sentence do that, all at the same time.

::fig no-la-ai::

To do so, each word carries three vectors, like three roles:

- **Query (Q)**: what I am looking for. "It" looks for an animal mentioned earlier.
- **Key (K)**: the sign I hold up for others to read. "Cat" says: I am an animal and the subject.
- **Value (V)**: the content I hand over if I am chosen.

::fig ba-vai::

The match between a query and a key is the **dot product** from part 0. Softmax turns scores into percentages. The new vector for "it" is the average of the values weighted by those percentages, so it now carries the meaning of "cat".

Nobody assigns these roles. They come from three matrices the model learns, and the picture puts them into words only to make them easier to grasp.

Why **several heads**? Because a word has several questions at once: who is "it"? where is my verb? is there a negation? Each head can handle one kind of question.

While writing text, the model does not have the later words yet, so we hide them with a **causal mask**.
* The query is what is sought, the key is the sign, the value is the content handed over.
* Attention is a weighted average: score by dot product, softmax, then mix the values.
* All words look at each other directly and in parallel; the price is a cost that grows with the square of the length.
> There is a gap: attention compares only content, so it does not know which word came first. "Cat bites dog" and "dog bites cat" look the same to it.

=== vi-tri
--- vi
? Làm sao để model biết "mèo cắn chó" khác "chó cắn mèo"?
< Self-attention cho mọi từ nhìn nhau cùng lúc. Bỏ đọc tuần tự thì nhanh, nhưng cũng mất luôn thông tin về thứ tự.
Nếu bạn cắt câu thành từng thẻ từ rồi xáo lên, self-attention vẫn tính ra y như cũ. Vậy phải ghi thứ tự vào thẻ.

**Cách đầu tiên**: cộng vào mỗi từ một vector cho biết "tôi đứng thứ mấy". Nó chạy được, nhưng model biết số ghế chứ không trực tiếp biết khoảng cách. Với ngôn ngữ, "cách tôi hai từ" thường quan trọng hơn "ở vị trí 57".

**RoPE**, cách mà đa số LLM hiện nay dùng, xoay vector của mỗi từ như xoay kim đồng hồ: đứng càng xa đầu câu thì xoay càng nhiều.

::fig kim-dong-ho::

Attention so hai từ bằng tích vô hướng, mà tích vô hướng phụ thuộc vào **góc giữa hai vector**. Cả hai cùng xoay thêm một lượng như nhau thì góc giữa chúng không đổi. Vì vậy điểm số chỉ phụ thuộc vào nội dung và khoảng cách, đúng điều ta muốn.

Một kim duy nhất sẽ quay hết vòng rồi trùng lại, nên RoPE dùng nhiều kim với tốc độ khác nhau, giống kim giây, kim phút, kim giờ.

Muốn model đọc văn bản dài hơn lúc huấn luyện, ta có thể cho kim quay chậm lại. Đó là ý chính của **YaRN** và các cách nối dài ngữ cảnh.
* Self-attention không biết thứ tự, nên phải thêm thông tin vị trí.
* RoPE xoay vector theo vị trí, nhờ đó điểm attention phụ thuộc vào khoảng cách giữa hai từ.
* Kéo dài ngữ cảnh thường là làm các góc xoay chậm lại.
> Đã có attention biết thứ tự. Giờ ghép nó với vài bộ phận nữa để thành một khối chồng được hàng chục lần.
--- en
? How does the model know that "cat bites dog" differs from "dog bites cat"?
< Self-attention lets all words look at each other at once. Dropping sequential reading is fast, but it also drops the word order.
Cut a sentence into word cards and shuffle them, and self-attention computes exactly the same thing. So the order must be written on the cards.

**The first way**: add to every word a vector saying "I am number so-and-so". It works, but the model learns seat numbers rather than distances. In language, "two words before me" usually matters more than "at position 57".

**RoPE**, used by most LLMs today, turns each word's vector like a clock hand: the further from the start, the more it turns.

::fig kim-dong-ho::

Attention compares two words by a dot product, and a dot product depends on the **angle between the vectors**. Turn both by the same amount and the angle between them does not change. So the score depends only on content and distance, exactly what we want.

A single hand would come full circle and repeat, so RoPE uses many hands at different speeds, like the second, minute and hour hands.

To read texts longer than those seen in training, we can make the hands turn more slowly. That is the core of **YaRN** and other ways of extending context.
* Self-attention has no sense of order, so position must be added.
* RoPE rotates vectors by position, making attention scores depend on the distance between words.
* Extending context usually means slowing the rotation.
> We now have attention that knows order. Next, combine it with a few more parts into a block that can be stacked dozens of times.

=== khoi-transformer
--- vi
? Ngoài attention, một khối Transformer còn cần gì để chồng được hàng chục lớp?
< Attention giúp các từ trao đổi thông tin. Nhưng trao đổi xong còn phải xử lý, và chồng nhiều lớp thì phải giữ cho tín hiệu không hỏng.
Hãy hình dung một nhóm người cùng viết một bản báo cáo trên bảng chung, lặp lại hai việc:

1. **Họp (attention)**: mọi người nhìn nhau, lấy thông tin mình cần.
2. **Ngồi nghĩ một mình (FFN)**: từng người xử lý thông tin vừa nhận, không nhìn ai. Đây là nơi chứa phần lớn tham số, và nhiều nghiên cứu cho thấy nhiều kiến thức của model nằm ở đây.

::fig dong-chinh::

Quy tắc quan trọng nhất là **chỉ viết thêm, không xóa** phần đã có. Đó là **residual**: đầu ra = đầu vào + phần mới. Bạn đã gặp ý này ở băng chuyền của LSTM. Nhờ nó, gradient có đường thẳng để đi từ lớp cuối về lớp đầu, và model có thể sâu hàng trăm lớp.

Việc còn lại là **chuẩn hóa (LayerNorm, RMSNorm)**: trước mỗi bước, đưa các con số về cùng một cỡ. Không có nó, qua hàng chục lớp cộng dồn, số sẽ phình ra và việc huấn luyện đổ vỡ.

Một khối là vậy: chuẩn hóa → họp → cộng vào, chuẩn hóa → nghĩ → cộng vào. LLM là khối này lặp lại hàng chục lần.
* Attention để các từ trao đổi; FFN để từng từ tự xử lý.
* Residual cộng phần mới vào dòng chính, nên thông tin và gradient đi thẳng được qua nhiều lớp.
* Chuẩn hóa giữ các con số ở cỡ ổn định để huấn luyện được mạng sâu.
> Cùng một khối này, chỉ đổi quyền "ai được nhìn ai", ta có ba họ model rất khác nhau: BERT, GPT và T5.
--- en
? Besides attention, what does a Transformer block need so that dozens can be stacked?
< Attention lets words exchange information. But what is exchanged must then be processed, and with many layers the signal has to stay healthy.
Picture a team writing a report on a shared board, repeating two activities:

1. **Meet (attention)**: everyone looks at the others and collects what they need.
2. **Think alone (FFN)**: each person processes what they received, looking at nobody. Most parameters live here, and much research suggests that a good deal of a model's knowledge does too.

::fig dong-chinh::

The most important rule is **only add, never erase**. That is the **residual connection**: output = input + something new. You met this idea on the LSTM's conveyor belt. It gives the gradient a straight road from the last layer to the first, so models can be a hundred layers deep.

The remaining part is **normalization (LayerNorm, RMSNorm)**: before each step, bring the numbers back to a common scale. Without it, after dozens of additions the numbers grow and training collapses.

That is a block: normalize → meet → add, normalize → think → add. An LLM repeats it dozens of times.
* Attention lets words exchange information; the FFN lets each word process it alone.
* Residual connections add to the main stream, so information and gradients pass straight through many layers.
* Normalization keeps numbers at a stable scale, which makes deep networks trainable.
> With this same block, changing only who may look at whom gives three very different families: BERT, GPT and T5.

=== ho-model
--- vi
? Vì sao BERT giỏi hiểu, còn GPT giỏi viết, dù cùng một loại khối?
< Bài trước dựng một khối Transformer. Bài này đổi đúng một thứ: mỗi từ được phép nhìn những từ nào.
Có hai bài tập để dạy máy ngôn ngữ, và bạn từng làm cả hai ở trường:

- **Điền vào chỗ trống**: "Con mèo ___ ăn vì nó no." Bạn được đọc cả hai phía. Đây là cách học của **BERT**. Vì nhìn được cả câu nên nó hiểu rất tốt, hợp để phân loại và tìm kiếm. Nhưng nó không quen viết tiếp.
- **Viết tiếp**: "Con mèo không ăn vì ___". Bạn chỉ có phần phía trước. Đây là cách học của **GPT**. Nhờ luôn tập đoán từ kế tiếp nên nó viết được văn bản dài tùy ý.

**T5** ghép hai phần: một nửa đọc cả câu nguồn, một nửa viết câu đích. Hợp với việc có đầu vào và đầu ra rõ ràng như dịch, tóm tắt.

::fig ba-mat-na::

Vì sao kiểu GPT chiếm ưu thế? Vì mọi việc đều có thể viết thành "viết tiếp". Muốn dịch thì viết "Dịch sang tiếng Anh: …" rồi để nó viết tiếp. Một model, một cách học, làm được mọi việc, và càng phóng to càng tốt lên.

BERT không biến mất. Các model tạo vector để tìm kiếm mà bạn sẽ gặp ở phần RAG thuộc họ này rất nhiều.
* BERT nhìn hai phía và học bằng điền chỗ trống: mạnh về hiểu và tìm kiếm.
* GPT chỉ nhìn phía trước và học bằng viết tiếp: mạnh về sinh chữ, là nền của LLM ngày nay.
* T5 có phần đọc và phần viết riêng: hợp với dịch và tóm tắt.
> Biết đủ các bộ phận rồi. Bài sau ghép chúng thành một GPT thật, nhỏ, chạy ngay trong trình duyệt của bạn.
--- en
? Why is BERT good at understanding and GPT good at writing, when both use the same block?
< The previous lesson built a Transformer block. This one changes a single thing: which words each word may look at.
There are two exercises for teaching a machine language, and you did both at school:

- **Fill in the blank**: "The cat did ___ eat because it was full." You may read both sides. This is how **BERT** learns. Seeing the whole sentence, it understands very well and suits classification and search. But it has no practice in continuing a text.
- **Keep writing**: "The cat did not eat because ___". You have only what comes before. This is how **GPT** learns. Always practising the next word, it can write text of any length.

**T5** joins the two: one half reads the whole source, the other writes the target. It suits tasks with a clear input and output, such as translation and summarization.

::fig ba-mat-na::

Why did the GPT style win? Because every task can be phrased as "keep writing". To translate, write "Translate into French: …" and let it continue. One model and one way of learning cover everything, and it keeps improving with size.

BERT has not disappeared. Many of the models that produce vectors for search, which you will meet in the RAG part, belong to this family.
* BERT looks both ways and learns by filling blanks: strong at understanding and search.
* GPT looks only backwards and learns by continuing text: strong at generation, the basis of today's LLMs.
* T5 has separate reading and writing parts: good for translation and summarization.
> You now know all the parts. The next lesson assembles them into a real, small GPT that runs in your browser.

=== mini-gpt
--- vi
? Ghép tất cả lại thì một GPT hoàn chỉnh trông thế nào, và nó viết ra chữ bằng cách nào?
< Bốn bài vừa rồi cho từng bộ phận: attention, vị trí, khối, và kiểu "viết tiếp" của GPT.
Hãy theo câu "Con mèo không ăn vì nó" đi qua model từ đầu tới cuối:

::fig vong-gpt::

1. **Tokenizer** cắt câu và đổi thành số (phần 1).
2. **Embedding** đổi mỗi số thành một vector (phần 1).
3. **N khối Transformer** lần lượt cho các từ trao đổi và xử lý. Sau vài khối, vector của "nó" đã mang nghĩa của "mèo" và "không ăn".
4. **Lớp cuối** lấy vector của từ cuối cùng, chấm điểm mọi từ trong từ điển.
5. **Chọn** một từ, ví dụ "no", nối vào câu, rồi chạy lại từ đầu để có từ kế tiếp.

Tức là ChatGPT viết một bài văn 500 token bằng cách lặp lại vòng này 500 lần. Nó không soạn sẵn cả bài.

Khi huấn luyện thì nhanh hơn nhiều. Vì mỗi từ chỉ nhìn phía trước, một câu 100 token cho ngay 100 bài tập đoán từ kế tiếp, chấm trong một lượt. Loss chính là cross-entropy ở phần 0, và các con số được chỉnh bằng AdamW.

Mọi thứ bạn đã học đều có mặt trong bài này. Đoạn code chỉ khoảng trăm dòng, nhưng khung của nó giống các LLM lớn.
* GPT là: token → vector → N khối → điểm cho mọi từ → chọn một từ, rồi lặp lại.
* Huấn luyện thì mọi vị trí được học song song; sinh chữ thì phải từng token một.
* Model lớn khác model nhỏ chủ yếu ở quy mô và dữ liệu, không phải ở khung.
> Khung đã xong. Nhưng phóng nó lên hàng trăm tỷ tham số và ngữ cảnh cả triệu token thì chi phí nổ tung. Phần 4 là các cách làm cho nó rẻ lại.
--- en
? Put together, what does a complete GPT look like, and how does it write?
< The last four lessons gave the parts: attention, position, the block, and GPT's "keep writing" style.
Follow the sentence "The cat did not eat because it was" through the model from start to end:

::fig vong-gpt::

1. The **tokenizer** cuts the sentence and turns it into numbers (part 1).
2. The **embedding** turns each number into a vector (part 1).
3. **N Transformer blocks** let words exchange and process information. After a few blocks, the vector for "it" carries the meaning of "cat" and "did not eat".
4. The **last layer** takes the final word's vector and scores every word in the vocabulary.
5. **Pick** one, say "full", append it, and run again for the next word.

So ChatGPT writes a 500-token essay by going round this loop 500 times. It does not compose the whole essay in advance.

Training is much faster. Since every word looks only backwards, a 100-token sentence gives 100 next-word exercises at once, marked in a single pass. The loss is the cross-entropy of part 0, and the numbers are adjusted with AdamW.

Everything you have learned appears in this lesson. The code is only about a hundred lines, but its skeleton is that of the large LLMs.
* A GPT is: tokens → vectors → N blocks → a score for every word → pick one, then repeat.
* In training, all positions learn in parallel; in generation, tokens come one at a time.
* Large models differ from small ones mainly in scale and data, not in skeleton.
> The skeleton is done. Scale it to hundreds of billions of parameters and a million tokens of context, though, and the cost explodes. Part 4 shows how to make it affordable again.
