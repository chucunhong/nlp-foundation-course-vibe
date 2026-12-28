=== rnn
--- vi
? Làm sao để máy đọc một câu từ trái sang phải và nhớ những gì đã đọc?
< Word embedding cho mỗi từ một vector, nhưng không nói gì về thứ tự. N-gram có thứ tự nhưng chỉ nhớ vài từ. RNN cố lấy cả hai.
Khi bạn đọc "Con mèo không ăn vì nó…", trong đầu bạn luôn có một bản tóm tắt của phần đã đọc. RNN làm đúng như vậy. Nó giữ một vector gọi là **trạng thái ẩn**, và ở mỗi từ thì làm một việc:

**trí nhớ mới = trộn(trí nhớ cũ, từ vừa đọc)**

Cùng một công thức, cùng bộ trọng số, dùng lại cho mọi từ. Nhờ vậy câu dài mấy cũng đọc được, và về lý thuyết thì không còn giới hạn "chỉ nhìn 2 từ" của n-gram.

::fig rnn-duoi::

Thực tế thì khác. Mỗi lần trộn, thông tin cũ bị pha loãng một chút, giống trò truyền tin qua nhiều người. Khi học, tín hiệu sửa lỗi cũng phải đi ngược qua từng bước đó. Nhân liên tiếp với số nhỏ hơn 1, sau 20 bước là gần như bằng 0: đó là **gradient tiêu biến**. Nếu nhân với số lớn hơn 1 thì ngược lại, nó **bùng nổ**.

Hậu quả: RNN học tốt quan hệ gần, còn quan hệ xa thì gần như không học được.
* RNN đọc từng từ, mỗi bước trộn từ mới vào trạng thái ẩn bằng cùng một bộ trọng số.
* Gradient tiêu biến làm RNN khó học quan hệ giữa hai từ cách xa nhau.
* Phải đọc tuần tự nên không tận dụng được GPU chạy song song.
> Nếu trí nhớ bị pha loãng vì bước nào cũng trộn lại tất cả, thì hãy cho mạng quyền chọn: cái gì giữ nguyên, cái gì quên.
--- en
? How can a machine read a sentence left to right and remember what it has read?
< Word embeddings give every word a vector but say nothing about order. N-grams keep order but remember only a few words. RNNs try to have both.
As you read "The cat did not eat because it…", you always carry a summary of what came before. An RNN does the same. It keeps a vector called the **hidden state**, and at every word it does one thing:

**new memory = mix(old memory, current word)**

The same formula with the same weights is reused for every word. So sentences of any length can be read, and in theory the n-gram limit of "only 2 words back" is gone.

::fig rnn-duoi::

Practice is different. Each mixing dilutes the old information a little, like a message whispered along a line of people. During training, the correction signal must also travel back through every step. Multiply repeatedly by a number below 1 and after 20 steps almost nothing is left: this is the **vanishing gradient**. With numbers above 1 it **explodes** instead.

The result: RNNs learn nearby relations well and distant ones hardly at all.
* An RNN reads word by word, mixing each new word into a hidden state with one shared set of weights.
* Vanishing gradients make relations between distant words hard to learn.
* Reading must be sequential, so parallel GPU hardware is poorly used.
> If memory is diluted because every step remixes everything, let the network choose what to keep untouched and what to forget.

=== lstm
--- vi
? Làm sao để trí nhớ không bị pha loãng sau mỗi từ?
< RNN trộn lại toàn bộ trí nhớ ở mỗi bước nên chuyện cũ phai rất nhanh.
Hãy tưởng tượng một băng chuyền chạy dọc theo câu, trên đó đặt các ghi chú. Đa số lúc, ghi chú cứ trôi thẳng, không ai đụng vào. Chỉ khi cần, có người bỏ bớt một ghi chú hoặc đặt thêm một cái mới. Băng chuyền đó là **trạng thái ô** của LSTM.

::fig bang-chuyen::

Áp vào câu ví dụ:

- Đọc "mèo": **cổng ghi** mở, ghi lại "chủ ngữ là một con vật".
- Đọc "không", "ăn", "vì": **cổng quên** gần như giữ nguyên ghi chú đó.
- Đọc "nó": **cổng đọc** mở, lấy ghi chú ra để hiểu "nó" là con mèo.

Không ai lập trình các cổng này. Mỗi cổng là một mạng nhỏ, tự học khi nào nên mở.

Vì sao gradient bớt tiêu biến? Trên băng chuyền, phép tính chính là **cộng**, không phải nhân lặp đi lặp lại. Khi cổng quên gần bằng 1, tín hiệu sửa lỗi đi ngược gần như nguyên vẹn. Bạn sẽ gặp lại đúng ý "đường thẳng để cộng vào" này ở residual của Transformer.

**GRU** là bản gọn hơn với hai cổng, thường cho kết quả tương đương.
* LSTM có một đường trí nhớ riêng, trên đó chủ yếu là phép cộng, nên thông tin đi được xa.
* Ba cổng (quên, ghi, đọc) là các van từ 0 đến 1 mà mạng tự học cách mở.
* LSTM giảm gradient tiêu biến chứ không xóa hẳn, và vẫn phải đọc tuần tự.
> LSTM đọc được một câu. Giờ thử việc khó hơn: đọc câu tiếng Việt rồi viết ra câu tiếng Anh, có độ dài khác.
--- en
? How do we stop memory from being diluted at every word?
< An RNN remixes its whole memory at each step, so old facts fade quickly.
Imagine a conveyor belt running along the sentence, carrying notes. Most of the time the notes just ride along untouched. Only when needed does someone remove a note or add a new one. That belt is the LSTM's **cell state**.

::fig bang-chuyen::

On our example sentence:

- Reading "cat": the **input gate** opens and writes "the subject is an animal".
- Reading "did not", "eat", "because": the **forget gate** keeps the note almost unchanged.
- Reading "it": the **output gate** opens and brings the note out, so that "it" is understood as the cat.

Nobody programs these gates. Each is a small network that learns when to open.

Why does the gradient vanish less? Along the belt the main operation is **addition**, not repeated multiplication. When the forget gate is near 1, the correction signal travels back almost intact. You will meet the same idea, a straight road that things are added to, as the residual connection in Transformers.

**GRU** is a slimmer version with two gates and usually similar results.
* An LSTM has a separate memory line where the main operation is addition, so information travels far.
* Three gates (forget, input, output) are valves from 0 to 1 that the network learns to set.
* LSTM reduces vanishing gradients without removing them, and still reads sequentially.
> An LSTM can read a sentence. Now something harder: read a sentence in one language and write it in another, with a different length.

=== seq2seq
--- vi
? Làm sao dịch một câu sang câu khác mà không phải nhớ cả câu trong một vector?
< LSTM nhớ tốt hơn, nhưng vẫn phải dồn mọi thứ vào một vector có kích thước cố định.
Cách dịch đầu tiên dùng hai LSTM. **Encoder** đọc hết câu nguồn rồi đưa ra một vector tóm tắt. **Decoder** nhìn vector đó và viết từng từ của câu đích.

Hãy thử đóng vai decoder: ai đó đọc cho bạn một đoạn dài 50 từ, đúng một lần, rồi bắt bạn dịch lại từ trí nhớ. Câu ngắn thì được. Câu dài thì sót và sai. Đó là **nút cổ chai**: câu 5 từ hay 50 từ cũng bị ép vào cùng một vector.

Người dịch thật không làm thế. Họ **để câu gốc trước mặt** và liếc lại đúng chỗ cần khi viết từng từ. **Attention** chính là cái liếc đó.

::fig co-chai::

Mỗi khi viết một từ, decoder làm ba việc: chấm điểm mọi từ nguồn xem từ nào đang liên quan, đổi điểm thành phần trăm, rồi trộn các từ nguồn theo phần trăm đó. Khi viết "cat", phần lớn chú ý dồn về "mèo".

Đây là lần đầu trong khóa học một từ được **nhìn thẳng** tới từ khác ở xa, không phải đi qua trí nhớ của các bước ở giữa. Ý này mạnh tới mức vài năm sau người ta bỏ luôn RNN.
* Seq2seq gồm encoder để đọc và decoder để viết, nên đầu vào và đầu ra dài khác nhau được.
* Nén cả câu vào một vector là nút cổ chai; câu càng dài càng mất thông tin.
* Attention cho decoder nhìn lại mọi từ nguồn: chấm điểm, đổi thành phần trăm, trộn lại.
> Decoder nhìn câu nguồn bằng attention thì tốt hơn hẳn. Vậy sao không cho các từ trong cùng một câu nhìn nhau, và bỏ luôn việc đọc tuần tự?
--- en
? How do we translate a sentence without holding all of it in one vector?
< LSTMs remember better, but everything must still fit in one vector of fixed size.
The first neural translators used two LSTMs. An **encoder** reads the whole source sentence and outputs a summary vector. A **decoder** looks at that vector and writes the target sentence word by word.

Try playing the decoder: someone reads you a 50-word passage once and asks you to translate it from memory. Short sentences are fine. Long ones lose details. This is the **bottleneck**: 5 words or 50, everything is squeezed into the same vector.

Real translators do not work that way. They **keep the source in front of them** and glance at the right spot for each word they write. **Attention** is that glance.

::fig co-chai::

For each word it writes, the decoder does three things: score every source word for relevance, turn the scores into percentages, and mix the source words by those percentages. When writing "chat" in French, most attention goes to "cat".

This is the first time in the course that one word **looks directly** at a distant one instead of going through the memory of every step between. The idea proved so strong that a few years later the RNN was dropped altogether.
* Seq2seq has an encoder to read and a decoder to write, so input and output can differ in length.
* Squeezing a sentence into one vector is a bottleneck; longer sentences lose more.
* Attention lets the decoder look back at every source word: score, turn into percentages, mix.
> Letting the decoder look at the source helps a lot. So why not let the words of one sentence look at each other, and drop sequential reading entirely?
