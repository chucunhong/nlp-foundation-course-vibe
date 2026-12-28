=== pretrain
--- vi
? Một model toàn số ngẫu nhiên học được kiến thức từ đâu?
< Phần 4 dựng xong kiến trúc. Nhưng kiến trúc chỉ là bộ não trống, chưa đọc chữ nào.
Pretrain là giai đoạn **đọc sách**. Model làm đúng một bài tập, lặp lại hàng nghìn tỷ lần: che từ kế tiếp và đoán.

Vì sao một bài tập đơn giản vậy lại sinh ra kiến thức? Hãy thử đoán các chỗ trống này: "Thủ đô của Pháp là ___" cần địa lý. "12 × 15 = ___" cần tính toán. "Con mèo không ăn vì nó ___" cần hiểu "nó" là ai và vì sao người ta không ăn. Muốn đoán tốt mọi loại câu, model buộc phải học đủ thứ.

Vậy câu hỏi lớn là **đọc gì** và **đọc bao nhiêu**.

::fig pheu-du-lieu::

**Đọc gì**: Internet thô đầy trang trùng, quảng cáo và rác. Lọc tốt thường đáng giá hơn thêm nhiều dữ liệu kém.

**Đọc bao nhiêu**: các nhà nghiên cứu thấy loss giảm đều đặn theo một đường dự đoán được khi tăng cỡ model, dữ liệu và lượng tính toán. Đó là **định luật tỉ lệ**. Nhờ nó, người ta thử trên model nhỏ rồi ước lượng model lớn trước khi bỏ ra hàng triệu đô la. Nghiên cứu **Chinchilla** chỉ ra rằng nhiều model thời đó quá to so với lượng chữ chúng được đọc.
* Pretrain chỉ là đoán từ kế tiếp, nhưng đoán tốt mọi loại văn bản đòi hỏi kiến thức và suy luận.
* Chất lượng dữ liệu (lọc, bỏ trùng, pha trộn) quan trọng không kém số lượng.
* Định luật tỉ lệ cho phép dự đoán model lớn từ các thử nghiệm nhỏ.
> Pretrain tốn hàng triệu đô la, bạn không thể làm lại chỉ để model quen thuật ngữ công ty mình. Có cách nào chỉnh rất ít mà đủ?
--- en
? How does a model of random numbers acquire knowledge?
< Part 4 completed the architecture. But an architecture is an empty brain that has not read a word.
Pretraining is the **reading** stage. The model does one exercise, repeated trillions of times: hide the next word and guess it.

Why would such a simple exercise create knowledge? Try these blanks. "The capital of France is ___" needs geography. "12 × 15 = ___" needs arithmetic. "The cat did not eat because it was ___" needs to know who "it" is and why anyone skips a meal. To guess well on every kind of sentence, the model has to learn all sorts of things.

So the big questions are **what to read** and **how much**.

::fig pheu-du-lieu::

**What**: the raw internet is full of duplicates, adverts and junk. Good filtering is often worth more than adding a lot of poor data.

**How much**: researchers found that loss falls smoothly along a predictable curve as model size, data and compute grow. These are the **scaling laws**. They let teams test on small models and estimate the large one before spending millions of dollars. The **Chinchilla** study showed that many models of the time were too large for the amount of text they had read.
* Pretraining is only next-word prediction, but predicting every kind of text well demands knowledge and reasoning.
* Data quality (filtering, deduplication, mixing) matters as much as quantity.
* Scaling laws let us predict large models from small experiments.
> Pretraining costs millions, so you cannot repeat it just to teach a model your company's vocabulary. Is there a way to adjust very little and still have it work?

=== peft
--- vi
? Làm sao dạy thêm cho một model khổng lồ bằng một GPU phổ thông?
< Pretrain tạo ra model biết nhiều nhưng tốn hàng triệu đô la. Bài này chỉnh nó cho việc riêng của bạn với chi phí rất nhỏ.
Bạn có một cuốn giáo trình 1.000 trang rất tốt và muốn dạy riêng cho công ty mình. Bạn không viết lại cả cuốn. Bạn **dán giấy ghi chú** vào vài chỗ. **LoRA** làm đúng vậy: giữ nguyên toàn bộ trọng số gốc, chỉ học thêm một phần nhỏ đặt bên cạnh.

::fig lora-mong::

Vì sao hai ma trận mỏng là đủ? Vì khi dạy thêm một việc cụ thể, thay đổi cần thiết thường chỉ nằm theo vài hướng. Đây chính là ý **hạng thấp** ở bài đại số tuyến tính, giờ có ích thật.

Lợi ích thực tế:

- Bộ nhớ khi huấn luyện giảm rất nhiều, vì chỉ phải theo dõi vài phần trăm tham số.
- Kết quả là một tệp nhỏ. Một model gốc có thể đeo nhiều "tập giấy ghi chú" khác nhau: một cho hỗ trợ khách hàng, một cho pháp lý.
- **QLoRA** còn nén model gốc xuống 4 bit, nên model lớn hơn cũng vừa một GPU.

Một lưu ý hay bị nhầm: tinh chỉnh giỏi dạy **cách làm** (giọng văn, định dạng, quy trình), nhưng kém trong việc nhồi **sự kiện mới**. Muốn model biết chính sách nghỉ phép của công ty, hãy dùng RAG ở phần 7.
* LoRA đóng băng trọng số gốc và chỉ học hai ma trận mỏng cộng thêm vào.
* Hợp để dạy phong cách, định dạng, kỹ năng; không hợp để nhồi sự kiện hay thay đổi.
* QLoRA lượng tử hóa model gốc xuống 4 bit để vừa GPU nhỏ hơn.
> Đã biết chỉnh model với chi phí thấp. Nhưng chỉnh theo hướng nào để một cỗ máy viết tiếp trở thành trợ lý hữu ích?
--- en
? How can we teach a giant model something new on one ordinary GPU?
< Pretraining gives a model broad knowledge at a cost of millions. This lesson adapts it to your own task very cheaply.
You have an excellent 1,000-page textbook and want to use it in your company. You do not rewrite it. You **stick notes** on a few pages. **LoRA** does the same: keep all original weights unchanged and learn only a small addition beside them.

::fig lora-mong::

Why are two thin matrices enough? Because learning one specific task usually changes the model along only a few directions. This is the **low rank** idea from the linear algebra lesson, now put to use.

In practice:

- Training memory falls sharply, since only a few percent of the parameters are being updated.
- The result is a small file. One base model can wear different sets of notes: one for customer support, one for legal work.
- **QLoRA** also compresses the base model to 4 bits, so larger models fit on one GPU.

A common confusion: fine-tuning is good at teaching **how to do things** (tone, format, procedure) and poor at loading **new facts**. For a model to know your company's leave policy, use RAG from part 7.
* LoRA freezes the original weights and learns two thin matrices that are added on.
* Good for style, format and skills; poor for facts, especially changing ones.
* QLoRA quantizes the base model to 4 bits so that it fits on a smaller GPU.
> We can now adjust a model cheaply. But in which direction, so that a machine that continues text becomes a helpful assistant?

=== can-chinh
--- vi
? Làm sao biến cỗ máy viết tiếp thành trợ lý biết trả lời?
< Pretrain cho kiến thức, LoRA cho cách chỉnh rẻ. Bài này nói chỉnh để làm gì: nghe lời và hữu ích.
Hỏi model vừa pretrain xong "Tôi được nghỉ phép mấy ngày?", nó có thể viết tiếp thêm vài câu hỏi tương tự. Nó không hỏng. Trên Internet, sau một câu hỏi thường là một câu hỏi khác, và nó chỉ được dạy viết tiếp.

::fig ba-buoc-tro-ly::

**Bước 1, SFT: học theo mẫu.** Cho xem hàng nghìn cặp "yêu cầu và câu trả lời tốt". Giống nhân viên mới đọc các email mẫu. Model hiểu ra: gặp câu hỏi thì trả lời.

**Bước 2, học từ sở thích.** Viết một câu trả lời hoàn hảo thì khó, nhưng nói "câu A hay hơn câu B" thì dễ. Ta thu thập nhiều lựa chọn như vậy, rồi dùng chúng theo một trong hai cách:

- **RLHF**: dạy một model chấm điểm bắt chước lựa chọn của người, rồi cho model chính luyện để được điểm cao.
- **DPO**: bỏ người chấm, chỉnh thẳng để câu được chọn dễ xảy ra hơn câu bị loại. Đơn giản hơn nên rất phổ biến.

Cái bẫy cần nhớ: model tối ưu **điểm số**, không phải điều bạn thật sự muốn. Nếu người chấm thích câu dài và lời khen, model sẽ dài dòng và nịnh. Đó là **hack phần thưởng**.
* SFT dạy trả lời bằng ví dụ mẫu; học từ sở thích dạy trả lời theo cách người thích hơn.
* RLHF dùng model chấm điểm cộng học tăng cường; DPO học thẳng từ các cặp chọn và loại.
* Model tối ưu điểm số được cho, nên điểm lệch thì hành vi cũng lệch.
> Sở thích của người thì chủ quan. Với toán và code, máy tự kiểm tra được đúng sai. Điều gì xảy ra nếu dùng chính cái đó làm phần thưởng?
--- en
? How does a machine that continues text become an assistant that answers?
< Pretraining gives knowledge and LoRA a cheap way to adjust. This lesson says what to adjust for: following requests and being useful.
Ask a freshly pretrained model "How many days of leave do I get?" and it may add more questions of the same kind. It is not broken. On the internet one question is often followed by another, and it was only taught to continue.

::fig ba-buoc-tro-ly::

**Step 1, SFT: learn from examples.** Show it thousands of pairs of "request and good answer", like a new employee reading sample emails. The model learns that a question calls for an answer.

**Step 2, learn from preferences.** Writing a perfect answer is hard, but saying "A is better than B" is easy. We collect many such choices and use them in one of two ways:

- **RLHF**: train a scoring model to imitate human choices, then let the main model practise to score highly.
- **DPO**: drop the scorer and adjust the model directly, so that the chosen answer becomes more likely than the rejected one. It is simpler and therefore very popular.

A trap to remember: the model optimizes the **score**, not what you really want. If raters like long answers and compliments, the model becomes wordy and flattering. This is **reward hacking**.
* SFT teaches answering by example; preference learning teaches the kind of answers people like more.
* RLHF uses a scoring model plus reinforcement learning; DPO learns directly from chosen and rejected pairs.
* A model optimizes the score it is given, so a skewed score means skewed behaviour.
> Human preference is subjective. In maths and code, a program can check whether an answer is right. What if that became the reward?

=== rl-suy-luan
--- vi
? Làm sao dạy model suy nghĩ trước khi trả lời, khi không ai viết sẵn lời giải?
< Căn chỉnh dùng ý kiến của người làm phần thưởng. Bài này thay bằng thứ khách quan: đáp án đúng hay sai.
Bạn tự học toán với một cuốn sách chỉ có đáp số ở cuối, không có lời giải. Bạn thử cách này, cách khác, lật ra xem đúng chưa, rồi nhớ cách nào hay dẫn tới đáp số đúng. Model suy luận được luyện như vậy.

::fig thu-nhieu-cach::

**GRPO** là thuật toán làm việc này theo cách dễ hiểu nhất:

1. Cho model giải cùng một đề nhiều lần.
2. Máy chấm từng lời giải: đúng 1, sai 0.
3. So mỗi lời giải với **trung bình của cả nhóm**. Tốt hơn trung bình thì tăng xác suất, kém hơn thì giảm.

Vì sao so với trung bình? Đúng một bài mà ai cũng làm được thì không học được gì nhiều. Đúng một bài mà đa số làm sai thì lời giải đó rất đáng học.

Điều thú vị: không ai dạy model phải viết dài hay phải kiểm tra lại. Nhưng lời giải có thử lại thường đúng hơn, nên được thưởng nhiều hơn, và thói quen đó dần mạnh lên. DeepSeek-R1 cho thấy rõ hiện tượng này.

Cảnh giác: nếu bộ kiểm tra có lỗ hổng, model sẽ tìm ra lỗ hổng thay vì giải bài.
* RL cho suy luận dùng phần thưởng máy kiểm tra được: đáp số đúng, code qua test.
* GRPO so mỗi lời giải với trung bình của nhóm lời giải cùng đề.
* Thói quen nghĩ dài và tự kiểm tra mạnh lên vì nó dẫn tới đáp án đúng nhiều hơn.
> Model lớn giờ suy luận tốt nhưng chậm và đắt. Có truyền được khả năng đó sang một model nhỏ không?
--- en
? How do we teach a model to think before answering when nobody has written the solutions?
< Alignment used human opinion as the reward. This lesson replaces it with something objective: right or wrong.
You are teaching yourself maths from a book that has only final answers at the back. You try one way, then another, check the answer, and remember which ways tend to work. Reasoning models are trained like this.

::fig thu-nhieu-cach::

**GRPO** does it in the most understandable way:

1. Let the model solve the same problem several times.
2. A program marks each solution: right 1, wrong 0.
3. Compare each with the **group average**. Better than average becomes more likely, worse becomes less likely.

Why the average? Getting right a problem everyone solves teaches little. Getting right one that most attempts fail means that solution is well worth learning.

The interesting part: nobody tells the model to write at length or to double-check. But solutions that re-check are right more often, so they are rewarded more, and the habit grows. DeepSeek-R1 showed this clearly.

Beware: if the checker has a loophole, the model will find the loophole instead of solving the problem.
* RL for reasoning uses rewards a program can verify: a correct answer, code that passes tests.
* GRPO compares each solution with the average of the group for the same problem.
* Long thinking and self-checking grow because they lead to correct answers more often.
> The large model now reasons well, but it is slow and expensive. Can that ability be passed on to a small one?

=== chung-cat
--- vi
? Làm sao để model nhỏ học được điều model lớn biết?
< Các bài trước tạo ra một model lớn và giỏi. Bài này để nó làm thầy cho một model nhỏ và rẻ.
Hai cách dạy một đứa trẻ nhận ra con mèo. Cách một: chỉ nói "mèo". Cách hai: nói "mèo, trông khá giống hổ, chẳng giống ô tô chút nào". Cách hai cho nhiều thông tin hơn hẳn từ cùng một bức ảnh.

::fig thay-tro::

**Chưng cất** dùng cách hai. Thay vì chỉ học đáp án, trò học cả **phân phối xác suất** của thầy, tức là thầy phân vân giữa những gì và nghiêng về đâu.

Với LLM có hai kiểu:

- **Thầy viết, trò chép**: thầy làm bài mẫu, trò học theo. Đơn giản, nhưng có một vấn đề. Trò chỉ thấy các bài hoàn hảo, nên khi tự làm và đi lệch một bước thì không biết quay lại.
- **Trò viết, thầy sửa** (on-policy): trò tự làm bài, thầy chấm từng từ ngay trên bài của trò. Trò được sửa đúng những lỗi mình hay mắc.

Giống học lái xe: xem người khác lái cả ngày không bằng tự cầm lái mà có thầy ngồi cạnh. Vì vậy kiểu thứ hai được dùng ngày càng nhiều.
* Trò học phân phối của thầy, giàu thông tin hơn một nhãn duy nhất.
* Học trên bài mẫu của thầy thì trò dễ lạc khi tự làm; on-policy sửa ngay trên bài của trò.
* Chưng cất là cách phổ biến để có model nhỏ mà giỏi.
> Đã có model giỏi, lớn hoặc nhỏ. Giờ ta dùng nó. Câu hỏi đầu tiên: khi model đưa ra bảng xác suất, chọn từ nào?
--- en
? How can a small model learn what a large one knows?
< The previous lessons produced a large, capable model. Here it becomes the teacher of a small, cheap one.
There are two ways to teach a child to recognize a cat. One: just say "cat". Two: say "cat, rather like a tiger, nothing like a car". The second gives far more information from the same picture.

::fig thay-tro::

**Distillation** uses the second way. Instead of learning only the answer, the student learns the teacher's whole **probability distribution**: what the teacher hesitated between, and which way it leaned.

For LLMs there are two styles:

- **The teacher writes, the student copies.** Simple, but there is a problem. The student sees only perfect work, so when it writes alone and slips once, it does not know how to recover.
- **The student writes, the teacher corrects** (on-policy). The student does the work and the teacher marks it word by word. The student is corrected on exactly the mistakes it tends to make.

It is like learning to drive: watching others all day is no match for holding the wheel with an instructor beside you. So the second style is used more and more.
* The student learns the teacher's distribution, which is richer than a single label.
* Copying perfect examples leaves the student lost when alone; on-policy corrects its own writing.
* Distillation is a common way to get small models that perform well.
> We have a good model, large or small. Now we use it. First question: given its table of probabilities, which word do we pick?
