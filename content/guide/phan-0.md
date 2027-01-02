=== ban-do
--- vi
? NLP đã đi con đường nào để từ viết luật bằng tay tới ChatGPT?
< 
Hãy lấy một câu ngắn: **"Con mèo không ăn vì nó no."** Bạn hiểu ngay "nó" là con mèo. Máy thì không. Lịch sử NLP là lịch sử của việc tìm cách cho máy làm được điều đó.

::fig thoi-ky::

Mỗi thời kỳ trả lời khác nhau cho cùng câu hỏi "máy biết gì về câu này?":

1. **Luật viết tay.** Chuyên gia viết: "nó" chỉ danh từ chỉ con vật đứng trước. Đúng với câu này, sai với câu kế tiếp, và không ai viết đủ luật.
2. **Đếm.** Đọc thật nhiều văn bản rồi đếm từ nào hay đi sau từ nào. Không cần luật, nhưng máy chỉ nhớ được vài từ gần nhất.
3. **Vector và mạng nơ-ron.** Mỗi từ thành một dãy số, từ gần nghĩa có dãy số gần nhau. Máy đọc lần lượt và cố nhớ, nhưng câu dài thì quên.
4. **Transformer.** Mỗi từ được nhìn thẳng tới mọi từ khác. "Nó" tìm thấy "mèo" trong một bước.
5. **Model lớn và công cụ.** Cùng kiến trúc đó, phóng to, học từ gần như cả Internet, rồi được dạy làm theo yêu cầu, suy luận và dùng công cụ.

Khóa học đi đúng thứ tự này. Câu về con mèo sẽ theo bạn từ đây tới phần 4, để mỗi kỹ thuật mới đều có chỗ so với kỹ thuật cũ.
* Mỗi thời kỳ ra đời để sửa một chỗ yếu cụ thể của thời kỳ trước.
* Ba hướng tiến: cần ít luật hơn, nhìn được xa hơn, một model làm được nhiều việc hơn.
* Ý cũ thường quay lại dưới dạng mới, nên học phần cũ không uổng.
> Từ thời kỳ thứ hai trở đi, mọi ý tưởng đều được viết bằng công thức. Bài sau dạy cách đọc chúng, để không công thức nào phía trước làm bạn khựng lại.
--- en
? How did NLP get from hand-written rules to ChatGPT?
< 
Take one short sentence: **"The cat did not eat because it was full."** You know at once that "it" is the cat. A machine does not. The history of NLP is the search for ways to make a machine see this.

::fig thoi-ky::

Each era gives a different answer to the same question: what does the machine know about this sentence?

1. **Hand-written rules.** An expert writes: "it" refers to the animal mentioned earlier. That works here, fails on the next sentence, and nobody can write enough rules.
2. **Counting.** Read a lot of text and count which word tends to follow which. No rules needed, but the machine remembers only the last few words.
3. **Vectors and neural networks.** Every word becomes a list of numbers, and words with similar meaning get similar lists. The machine reads in order and tries to remember, but forgets in long sentences.
4. **The Transformer.** Every word can look directly at every other word. "It" finds "cat" in one step.
5. **Large models and tools.** The same architecture, scaled up, trained on much of the internet, then taught to follow requests, reason and use tools.

The course follows this order. The cat sentence stays with you from here to part 4, so that each new technique can be compared with the one before it.
* Each era appeared to fix one specific weakness of the era before.
* Three directions of progress: fewer rules, longer reach, one model for more tasks.
* Old ideas often return in new form, so time spent on them is not wasted.
> From the second era on, every idea is written as a formula. The next lesson teaches how to read them, so that none of the formulas ahead stops you.

=== ky-hieu
--- vi
? Làm sao đọc một công thức như đọc một câu văn?
< Bài trước kể chuyện bằng lời. Từ đây có công thức, nên cần học bảng chữ cái trước.
Giả sử bạn chơi một trò: 20% cơ hội được 10 đồng, 80% không được gì. Trung bình mỗi lượt được bao nhiêu? Bạn tính nhẩm: 0,2 × 10 + 0,8 × 0 = 2 đồng.

::fig cau-cong-thuc::

Người viết toán ghi đúng phép tính đó thành $\sum_i p_i x_i$. Không có gì mới ngoài chữ viết tắt:

- $x_i$ là số tiền của khả năng thứ $i$, $p_i$ là xác suất của nó.
- Hai chữ đứng cạnh nhau là nhân.
- $\sum$ là "làm vậy với từng khả năng, rồi cộng hết".

Khi gặp công thức dài, hãy làm ba việc: gọi tên từng chữ, hỏi vì sao nó có dạng đó, rồi **thay số nhỏ vào và tính tay**. Việc thứ ba quan trọng nhất: tính được một lần thì công thức hết đáng sợ.
* $\sum$ là vòng lặp cộng, $\prod$ là vòng lặp nhân, $\log$ biến nhân thành cộng.
* Tích vô hướng đo hai vector hợp nhau tới đâu; đạo hàm cho biết nên tăng hay giảm một con số.
* Mọi công thức lớn trong khóa đều có khung Nghĩa, Vì sao, Ví dụ ở ngay bên dưới.
> Đã đọc được ký hiệu, ta dùng ngay cho câu hỏi đầu tiên: đo model đoán từ kế tiếp giỏi tới đâu.
--- en
? How do you read a formula the way you read a sentence?
< The previous lesson told the story in words. Formulas start here, so we need the alphabet first.
Suppose you play a game: a 20% chance of winning 10 coins and an 80% chance of nothing. How much do you win per round on average? In your head: 0.2 × 10 + 0.8 × 0 = 2 coins.

::fig cau-cong-thuc::

Mathematicians write that same calculation as $\sum_i p_i x_i$. Nothing is new except the shorthand:

- $x_i$ is the amount in case $i$, and $p_i$ is its probability.
- Two letters side by side are multiplied.
- $\sum$ says "do this for every case, then add it all up".

With a long formula, do three things: name each letter, ask why it has that shape, then **put in small numbers and work it out by hand**. The third matters most: once you have computed it, a formula stops being frightening.
* $\sum$ is a loop that adds, $\prod$ a loop that multiplies, and $\log$ turns multiplication into addition.
* A dot product measures how well two vectors match; a derivative says whether to raise or lower a number.
* Every large formula in the course has a Meaning, Why and Example box right below it.
> Now that we can read the symbols, we use them for the first question: how well does a model predict the next word?

=== xac-suat
--- vi
? Làm sao dùng một con số để nói model đoán từ kế tiếp giỏi hay dở?
< Từ thời đếm đến nay, model nào cũng cố đoán chữ tốt hơn. Muốn nói "tốt hơn" thì phải đo được, và giờ bạn đã đọc được $\sum$ và $\log$, hai ký hiệu mà phép đo ấy cần.
Che từ cuối của câu quen thuộc: "Con mèo không ăn vì nó ___". Bạn đoán "no", có thể "mệt", khó mà là "bay". Model cũng vậy: nó không đưa ra một từ, mà chia **100% niềm tin** cho mọi từ trong từ điển.

::fig doan-tu::

Khi đáp án thật lộ ra, ta chấm điểm bằng **độ bất ngờ**:

- Đáp án là từ model cho 50%: ít bất ngờ, 1 bit.
- Đáp án là từ model cho 25%: 2 bit. Cứ xác suất giảm một nửa thì thêm 1 bit.
- Đáp án là từ model cho gần 0%: bất ngờ rất lớn. Model bị phạt nặng vì đã quá tự tin vào điều sai.

Lấy trung bình độ bất ngờ trên cả văn bản, ta có **cross-entropy**, chính là "loss" mà bạn thấy khi huấn luyện LLM. Đổi nó về dạng dễ hình dung hơn là **perplexity**: perplexity 8 nghĩa là model phân vân như đang chọn giữa 8 từ có khả năng ngang nhau. Càng thấp càng tốt.
* Model ngôn ngữ trả về một phân phối xác suất, không phải một từ.
* Loss là độ bất ngờ trung bình trước đáp án thật; đoán đúng mà tự tin thì loss thấp.
* Perplexity là "số lựa chọn model đang phân vân".
> Đã có thước đo. Câu hỏi kế tiếp: model có hàng triệu con số bên trong, làm sao biết phải chỉnh số nào để loss giảm?
--- en
? How can one number say how well a model predicts the next word?
< Since the counting era, every model has tried to predict text better. To say "better" we must measure, and you can now read $\sum$ and $\log$, the two symbols that measurement needs.
Hide the end of our sentence: "The cat did not eat because it was ___". You guess "full", perhaps "tired", hardly "flying". A model does the same. It does not output one word; it divides **100% of its belief** among all words in its vocabulary.

::fig doan-tu::

When the true word is revealed, we score the model by its **surprise**:

- The answer had 50%: little surprise, 1 bit.
- The answer had 25%: 2 bits. Each halving of the probability adds 1 bit.
- The answer had almost 0%: enormous surprise. The model pays heavily for being so sure of something wrong.

Average the surprise over a whole text and you get **cross-entropy**, the "loss" you see when an LLM is trained. A friendlier form is **perplexity**: a perplexity of 8 means the model hesitates as if choosing among 8 equally likely words. Lower is better.
* A language model returns a probability distribution, not a word.
* Loss is the average surprise at the true answer; confident and right means low loss.
* Perplexity is the number of choices the model is hesitating between.
> We now have a measure. Next question: a model has millions of numbers inside, so how do we know which ones to change to lower the loss?

=== mang-noron
--- vi
? Model sai rồi, vậy phải sửa con số nào bên trong, và sửa bao nhiêu?
< Bài trước cho ta loss, một con số nói model sai bao nhiêu. Nhưng loss không nói lỗi nằm ở đâu.
Thử với model nhỏ nhất: `đoán = w × x + b`. Cho x = 2, w = 3, b = 1 thì đoán được 7, trong khi đáp án là 10. Sai 3 đơn vị, bình phương lên được loss 9.

::fig lan-truyen-nguoc::

Đi từ trái sang phải để tính kết quả gọi là **lượt đi**. Đi từ phải sang trái để hỏi "ai chịu trách nhiệm?" gọi là **lan truyền ngược**:

1. Loss đổi thế nào nếu số đoán nhích lên một chút? Giảm, với tốc độ 6. Ta ghi −6.
2. Số đoán đổi thế nào nếu w nhích lên? Tăng nhanh gấp x = 2 lần. Nhân hai số lại: w chịu trách nhiệm −12.
3. b ảnh hưởng trực tiếp nên chịu −6.

Số âm nghĩa là "tăng lên thì loss giảm". Ta tăng w lên 3,6 và b lên 1,3, đoán được 8,5, loss còn 2,25. Lặp lại là model học.

Mạng nơ-ron thật chỉ là rất nhiều phép tính như vậy nối nhau, cộng một chỗ **bẻ cong** (ReLU, GELU) giữa các lớp. Không có chỗ bẻ cong, chồng bao nhiêu lớp cũng chỉ tương đương một lớp.
* Lan truyền ngược chia trách nhiệm về lỗi cho từng tham số, bằng cách nhân các đạo hàm từ cuối về đầu.
* Gradient âm: tăng tham số thì loss giảm. Gradient dương: ngược lại.
* Hàm phi tuyến giữa các lớp là thứ làm cho mạng sâu có ích.
> Ta đã biết hướng cần chỉnh. Nhưng bước dài hay ngắn? Bước quá dài thì văng ra ngoài, quá ngắn thì học cả năm không xong.
--- en
? The model is wrong. Which numbers inside should change, and by how much?
< The previous lesson gave us the loss, one number saying how wrong the model is. It does not say where the fault lies.
Try the smallest possible model: `guess = w × x + b`. With x = 2, w = 3, b = 1 the guess is 7, while the answer is 10. The error is 3; squared, the loss is 9.

::fig lan-truyen-nguoc::

Going left to right to compute the result is the **forward pass**. Going right to left to ask "who is responsible?" is **backpropagation**:

1. How does the loss change if the guess rises a little? It falls, at rate 6. Write −6.
2. How does the guess change if w rises? By x = 2 times as much. Multiply: w is responsible for −12.
3. b acts directly, so its share is −6.

A negative number means "increase me and the loss falls". Raise w to 3.6 and b to 1.3: the guess becomes 8.5 and the loss 2.25. Repeating this is learning.

A real network is a long chain of such steps, plus a **bend** (ReLU, GELU) between layers. Without the bend, any number of stacked layers equals a single layer.
* Backpropagation assigns blame to every parameter by multiplying derivatives from the end back to the start.
* Negative gradient: raising the parameter lowers the loss. Positive: the opposite.
* The nonlinearity between layers is what makes depth useful.
> We know the direction. But how long should each step be? Too long and we fly out of the valley, too short and training never ends.

=== toi-uu
--- vi
? Biết hướng đi xuống rồi, bước thế nào cho nhanh mà không văng ra ngoài?
< Bài trước cho biết mỗi tham số nên tăng hay giảm. Bài này quyết định mỗi lần đổi bao nhiêu.
Hãy hình dung loss là một thung lũng, và bạn đứng trong sương mù, chỉ biết độ dốc dưới chân. Thung lũng của mạng nơ-ron thường **hẹp và dài**: hai vách rất dốc, còn dọc đáy thì gần như phẳng.

::fig thung-lung::

- **SGD** cứ đi thẳng xuống dốc. Vì vách dốc hơn đáy, nó nảy qua nảy lại giữa hai vách và tiến rất chậm.
- **Momentum** nhớ hướng vừa đi. Các lần nảy trái phải triệt tiêu nhau, phần đi dọc đáy cộng dồn lại.
- **Adam** cho mỗi tham số một cỡ bước riêng: tham số có gradient luôn lớn thì bước nhỏ lại, gradient luôn nhỏ thì bước lớn hơn.
- **AdamW** là Adam với phần kéo trọng số về gần 0 được làm tách riêng cho đúng. Đây là lựa chọn quen thuộc để huấn luyện LLM.
- **Muon** nhìn cả ma trận thay vì từng số, để mọi hướng đều được học, không chỉ vài hướng mạnh nhất.

Ngoài hướng và cỡ bước còn có **lịch learning rate**: khởi động nhỏ, tăng dần, rồi giảm dần về cuối, giống lái xe ra khỏi bãi, chạy đều, rồi giảm tốc khi gần tới.
* Momentum khử dao động; Adam cho mỗi tham số một cỡ bước riêng.
* AdamW là lựa chọn mặc định an toàn; Muon là đối thủ mới cho các ma trận lớn.
* Learning rate là siêu tham số quan trọng nhất: loss vọt lên thường do nó quá cao.
> Từ đây ta sẽ gặp vector và ma trận ở khắp nơi. Bài sau ôn bốn ý đại số tuyến tính đủ dùng cho cả khóa.
--- en
? We know which way is down. How do we step quickly without flying out?
< The previous lesson told each parameter whether to go up or down. This one decides how far.
Picture the loss as a valley, with you in fog, feeling only the slope under your feet. Neural network valleys are usually **narrow and long**: steep walls, and a floor that is almost flat.

::fig thung-lung::

- **SGD** walks straight downhill. Since the walls are steeper than the floor, it bounces from wall to wall and advances slowly.
- **Momentum** remembers the direction of travel. Left and right bounces cancel, while movement along the floor adds up.
- **Adam** gives each parameter its own step size: smaller if its gradients are always large, larger if they are always small.
- **AdamW** is Adam with the pull of weights toward zero done separately and correctly. It is the familiar choice for training LLMs.
- **Muon** looks at a whole matrix rather than single numbers, so that all directions are learned, not only the few strongest.

Besides direction and size there is the **learning rate schedule**: start small, warm up, then decay toward the end, like leaving a car park, cruising, and slowing down near the destination.
* Momentum cancels oscillation; Adam gives each parameter its own step size.
* AdamW is the safe default; Muon is the newer contender for large matrices.
* The learning rate is the most important hyperparameter: a loss spike usually means it is too high.
> From here on, vectors and matrices are everywhere. The next lesson reviews the four ideas of linear algebra the course needs.

=== dai-so
--- vi
? Khi mọi thứ đã thành dãy số, làm sao biết hai thứ giống nhau và nén chúng thế nào?
< Ba bài trước nói về một model học ra sao. Bên trong model, chữ nghĩa đều là vector và mọi lớp đều là phép nhân ma trận.
Giả sử mỗi con vật được mô tả bằng hai số: "có lông" và "chạy bằng động cơ". Mèo là (0,9; 0), chó là (0,8; 0,1), ô tô là (0; 0,9). Vẽ ra giấy, mèo và chó chỉ về gần cùng hướng, ô tô chỉ hướng khác hẳn.

::fig goc-vector::

Bốn ý sau là đủ cho cả khóa:

1. **Tích vô hướng**: nhân từng cặp số rồi cộng lại. Hai vector cùng hướng cho số lớn. Đây là phép "đo độ khớp" bên trong attention và tìm kiếm.
2. **Cosine**: cũng là tích vô hướng, nhưng bỏ qua độ dài, chỉ còn xét góc. Hợp khi so nghĩa, vì văn bản dài không nên được lợi chỉ vì nó dài.
3. **Nhân với ma trận**: biến một vector thành vector khác, như xoay, kéo dãn, hoặc chiếu xuống ít chiều hơn. Mỗi lớp trong mạng là một phép như vậy.
4. **Hạng thấp**: nhiều ma trận lớn thật ra chỉ chứa vài "hướng" quan trọng. Giữ các hướng đó, bỏ phần còn lại, ta nén được rất nhiều. LoRA và MLA ở các phần sau đều dùng ý này.
* Tích vô hướng lớn nghĩa là hai vector cùng hướng; cosine bỏ ảnh hưởng của độ dài.
* Nhân ma trận là biến đổi vector: xoay, kéo, chiếu.
* Hạng thấp: một ma trận lớn có thể viết gần đúng bằng tích của hai ma trận mỏng.
> Hết phần nền toán. Giờ ta quay lại với chữ thật, và gặp ngay một chuyện bất ngờ: hai chuỗi nhìn giống hệt nhau mà máy bảo là khác.
--- en
? Once everything is a list of numbers, how do we compare two things, and how do we compress them?
< The last three lessons covered how a model learns. Inside the model, words are vectors and every layer is a matrix multiplication.
Suppose we describe things with two numbers, "furry" and "has an engine". Cat is (0.9, 0), dog is (0.8, 0.1), car is (0, 0.9). On paper, cat and dog point almost the same way, and car points somewhere else entirely.

::fig goc-vector::

Four ideas are enough for the whole course:

1. **Dot product**: multiply pairs of numbers and add. Vectors pointing the same way give a large result. This is the "how well do we match" operation inside attention and search.
2. **Cosine**: a dot product that ignores length and keeps only the angle. Good for comparing meaning, since a long text should not win merely for being long.
3. **Multiplying by a matrix**: turns one vector into another by rotating, stretching, or projecting to fewer dimensions. Every network layer does this.
4. **Low rank**: many large matrices contain only a few important directions. Keep those, drop the rest, and you compress a lot. LoRA and MLA later both use this idea.
* A large dot product means two vectors point the same way; cosine removes the effect of length.
* Multiplying by a matrix transforms a vector: rotate, stretch, project.
* Low rank: a big matrix can be approximated by the product of two thin ones.
> That completes the maths. Back to real text, and an immediate surprise: two strings that look identical, yet the machine says they differ.
