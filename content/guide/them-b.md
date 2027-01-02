=== residual-loop
--- vi
? Có thể làm model sâu hơn mà không thêm tham số không?
< Khối Transformer cộng phần mới vào dòng chính, và mỗi lớp có trọng số riêng. Bài này đặt lại câu hỏi với cả hai điều đó.
Đọc một đoạn khó, bạn không đổi bộ não khác cho lần đọc thứ hai. Bạn đọc lại bằng cùng bộ não. **Transformer lặp** làm vậy: cho dữ liệu đi qua cùng một nhóm lớp nhiều vòng.

::fig chong-hay-lap::

Hướng thứ hai là sửa chính phép cộng. Thay vì một dòng chính duy nhất, **Hyper-Connections** dùng vài dòng song song và học cách trộn chúng; **Attention Residuals** cho mỗi lớp tự chọn đọc lại lớp nào phía trước. Khó nhất là giữ cho tín hiệu không phình ra sau hàng chục lần trộn.
* Lặp lại cùng nhóm lớp cho thêm độ sâu mà không thêm tham số, nhưng vẫn tốn thời gian tính.
* Hyper-Connections thay một dòng residual bằng nhiều dòng được trộn.
* Các lớp có thể chọn đọc lại lớp cũ, thay vì chỉ nhận tổng.
> Ứng với câu hỏi số 5 (các lớp nối nhau thế nào) ở bài đọc kiến trúc.
--- en
? Can a model be made deeper without adding parameters?
< A Transformer block adds to the main stream, and every layer has its own weights. This lesson questions both.
When you reread a hard paragraph, you do not swap in another brain. You use the same one again. A **looped Transformer** does this: it sends the data through the same group of layers several times.

::fig chong-hay-lap::

The second direction changes the addition itself. Instead of one main stream, **Hyper-Connections** use several in parallel and learn how to mix them; **Attention Residuals** let each layer choose which earlier layers to read. The hard part is keeping the signal from growing after dozens of mixes.
* Looping the same layers adds depth without parameters, though it still costs computing time.
* Hyper-Connections replace one residual stream with several mixed ones.
* Layers may choose which earlier layers to read instead of receiving only the sum.
> This is question 5, how layers connect, in the lesson on reading architectures.

=== diffusion-lm
--- vi
? Có nhất thiết phải viết từ trái sang phải không?
< GPT viết từng từ, từ trái sang phải. Bài này viết theo kiểu khác hẳn.
Giải ô chữ, bạn điền chỗ chắc trước, rồi các ô đó giúp đoán ô còn lại. Không ai giải ô chữ lần lượt từ ô số 1.

::fig dien-o::

**Mô hình khuếch tán cho chữ** học như BERT, bằng cách đoán ô bị che, nhưng che nhiều hay ít tùy lúc. Khi viết thì bắt đầu từ toàn ô trống và điền dần. Lợi ích là nhiều từ mỗi lượt nên có thể nhanh. Cái khó là các ô điền **cùng lúc** không nhìn thấy nhau, nên có thể không ăn khớp.
* Điền nhiều ô mỗi lượt, ở bất kỳ vị trí nào, chỗ chắc trước.
* Số lượt ít hơn số từ nên có thể nhanh hơn viết từng từ.
* Các ô điền cùng lúc dễ mâu thuẫn; bớt số lượt thì nhanh hơn nhưng kém hơn.
> Ý viết nháp nhiều từ một lúc cũng gặp ở bài speculative.
--- en
? Must text be written from left to right?
< GPT writes word by word, left to right. This lesson writes in a completely different way.
In a crossword you fill in the sure answers first, and those help with the rest. Nobody solves it strictly from square 1.

::fig dien-o::

A **diffusion language model** learns like BERT, by guessing hidden words, but the amount hidden varies. To write, it starts with all blanks and fills them gradually. The benefit is several words per round, so it can be fast. The difficulty is that blanks filled **at the same moment** cannot see each other and may not fit together.
* It fills several blanks per round, anywhere, the surest first.
* Fewer rounds than words, so it can be faster than writing word by word.
* Blanks filled together may clash; fewer rounds are faster but worse.
> Drafting several words at once also appears in the speculative decoding lesson.

=== tieng-noi
--- vi
? Làm sao đi từ 16.000 con số mỗi giây tới vài chữ?
< Bài đa phương thức cắt ảnh thành ô. Bài này cắt âm thanh thành lát.
Bản nhạc ghi cao độ theo thời gian. **Phổ âm** cũng vậy: mỗi cột là một lát thời gian rất ngắn, mỗi hàng là một độ cao, ô đậm là âm mạnh.

::fig song-thanh-chu::

Có phổ rồi, việc còn lại giống dịch: đọc một chuỗi, viết ra chuỗi khác. Chỗ riêng của tiếng nói là hai chuỗi dài rất khác nhau và không ai đánh dấu chữ nào ứng với lát nào. **CTC** giải bằng cách cho phép ô trống và chữ lặp, rồi cộng mọi cách khớp có thể. Chiều ngược lại, từ chữ ra tiếng, nay thường biến âm thanh thành token rồi cho Transformer viết tiếp.
* Phổ âm biến sóng thành một bức tranh thời gian × cao độ.
* CTC học được dù không ai đánh dấu chữ nào ở lát nào.
* Trợ lý giọng nói cần nhanh: người nghe nhận ra độ trễ trên vài trăm mili giây.
> Đo nhận dạng tiếng nói bằng WER, chính là khoảng cách sửa ở phần 1.
--- en
? How do we get from 16,000 numbers a second to a few words?
< The multimodal lesson cut images into squares. This one cuts sound into slices.
Sheet music shows pitch over time. So does a **spectrogram**: each column is a very short slice of time, each row a pitch, and dark cells are strong sounds.

::fig song-thanh-chu::

From there it resembles translation: read one sequence, write another. What is special about speech is that the two lengths differ greatly and nobody marks which letter belongs to which slice. **CTC** solves this by allowing blanks and repeats and summing over every possible match. In the other direction, text to speech, sound is now often turned into tokens that a Transformer continues.
* A spectrogram turns the wave into a picture of time × pitch.
* CTC learns even though nobody marks which letter is in which slice.
* Voice assistants must be quick: listeners notice delays above a few hundred milliseconds.
> Speech recognition is scored by WER, which is the edit distance of part 1.

=== mien-khac
--- vi
? Vì sao kiến trúc viết văn lại dùng được cho protein và robot?
< Bài họ model cho thấy GPT chỉ đoán phần tử kế tiếp. Nó không hề biết phần tử đó là chữ.
Người chơi cờ giỏi đoán nước kế tiếp từ các nước đã đi. Đổi "nước cờ" thành "axit amin" hay "góc xoay của cánh tay robot" thì bài toán vẫn cùng một dạng.

::fig doi-token::

Muốn sang miền mới, hỏi ba câu: token là gì, dữ liệu ở đâu, kiểm đúng sai bằng gì. Câu thứ ba quyết định tốc độ tiến bộ. Code tiến rất nhanh vì chạy test là biết ngay. Robot chậm hơn vì mỗi lần thử tốn thời gian và có thể làm vỡ đồ.
* Transformer đoán phần tử kế tiếp của chuỗi, bất kể chuỗi gì.
* Ba câu hỏi khi sang miền mới: token, dữ liệu, cách kiểm chứng.
* Miền nào kiểm chứng nhanh và rẻ thì tiến nhanh.
> Lý do code dẫn đầu cũng là lý do của phần thưởng kiểm được ở phần 5.
--- en
? Why does an architecture for writing also work for proteins and robots?
< The model-family lesson showed that GPT only predicts the next element. It has no idea the element is a word.
A good chess player predicts the next move from those already played. Replace "move" with "amino acid" or "joint angle of a robot arm" and the problem has the same form.

::fig doi-token::

To enter a new field, ask three questions: what is a token, where is the data, how is correctness checked? The third decides how fast progress is. Code advances quickly because running tests tells you at once. Robotics is slower because each trial takes time and may break something.
* A Transformer predicts the next element of a sequence, whatever the sequence is.
* Three questions for a new field: tokens, data, checking.
* Fields with quick, cheap checking advance quickly.
> The reason code leads is also the reason for verifiable rewards in part 5.

=== tri-nho-dai
--- vi
? Quá khứ dài hơn ngữ cảnh thì cất ở đâu?
< Bài attention thưa chọn vài từ để nhìn, bài tuyến tính nén mọi thứ vào một trạng thái. Bài này nhìn chung mọi cách nhớ.
Bạn nhớ chuyện cũ theo ba kiểu: giữ nguyên lá thư, chỉ nhớ đại ý, hoặc cất thư vào tủ và nhớ là nó ở đó.

::fig ba-kho-nho::

Không cách nào thắng ở mọi mặt. Cần tra đúng một con số thì phải giữ nguyên hoặc cất ra ngoài. Cần nắm mạch chuyện thì nén là đủ. Hệ thật thường ghép: nén phần cũ thành tóm tắt, đồng thời lưu bản gốc ra tệp để tra lại khi cần.
* Ba lựa chọn: giữ nguyên, nén lại, cất ra ngoài.
* Bộ nhớ cố định thì chắc chắn mất chi tiết khi quá đầy.
* Nén prompt bỏ các từ ít thông tin để giảm tiền, đổi lấy rủi ro mất ý.
> Cách ghép tóm tắt với tệp gốc quay lại ở bài harness và agent chạy dài.
--- en
? When the past is longer than the context, where do we keep it?
< The sparse attention lesson picked a few words to look at; the linear one squeezed everything into a state. This lesson surveys all ways of remembering.
You remember old events in three ways: keep the letter, recall only the gist, or file the letter and remember where it is.

::fig ba-kho-nho::

None wins everywhere. To look up an exact number you must keep it whole or file it. To follow the story, compression is enough. Real systems usually combine them: compress the old part into a summary and also save the original to a file for later look-up.
* Three choices: keep it whole, compress it, store it outside.
* A fixed-size memory must lose detail once it is overfull.
* Prompt compression drops low-information words to save money, at the risk of losing meaning.
> Summary plus original file returns in the harness and long-running agent lessons.

=== phan-tan
--- vi
? Model không vừa một GPU thì huấn luyện bằng cách nào?
< Bài pretrain nói cần model lớn và rất nhiều dữ liệu. Bài này nói chuyện máy móc phía sau.
Một nhà bếp nhận quá nhiều món. Có thể mở thêm bếp giống hệt, mỗi bếp nấu vài bàn. Có thể chia công đoạn: người sơ chế, người nấu. Hoặc hai người cùng làm một món.

::fig chia-viec::

Chia kiểu nào cũng phải **trao đổi**, và trao đổi thường là chỗ chậm. Vì vậy cách cắt từng lớp chỉ dùng giữa các GPU nối rất nhanh trong cùng máy, còn chia theo lớp dùng được giữa các máy. **ZeRO** sửa một lãng phí riêng: khi mọi GPU giữ bản sao giống nhau của sổ sách huấn luyện thì chia sổ đó ra, mỗi GPU giữ một phần.
* Chia dữ liệu, chia theo lớp, cắt từng lớp; model lớn dùng cả ba.
* Huấn luyện tốn khoảng 16 byte mỗi tham số với AdamW, gấp 8 lần khi chỉ lưu trọng số 16 bit.
* Truyền dữ liệu giữa các GPU thường là chỗ nghẽn.
> Cho biết vì sao LoRA, vốn chỉ học rất ít tham số, lại tiện đến vậy.
--- en
? If a model does not fit on one GPU, how is it trained?
< The pretraining lesson called for large models and huge data. This one covers the machinery behind them.
A kitchen gets too many orders. It can open identical kitchens, each serving some tables. It can split the stages: one prepares, one cooks. Or two people can work on the same dish.

::fig chia-viec::

Every split requires **communication**, and that is usually the slow part. So cutting single layers is used only between GPUs with very fast links in one machine, while splitting by layers works across machines. **ZeRO** removes a particular waste: when every GPU keeps an identical copy of the training bookkeeping, divide it so that each holds a share.
* Split the data, split by layers, cut each layer; large models use all three.
* Training with AdamW takes about 16 bytes per parameter, 8 times the 16-bit weights alone.
* Moving data between GPUs is often the bottleneck.
> It shows why LoRA, which trains very few parameters, is so convenient.

=== hoc-lien-tuc
--- vi
? Dạy model điều mới thì làm sao để nó không quên điều cũ?
< LoRA cho cách dạy thêm rẻ. Bài này nói về tác dụng phụ của việc dạy thêm.
Bạn chuyển sang lái xe bên trái đường vài tháng, về nhà lái bên phải lại lúng túng. Mạng nơ-ron còn quên nhanh hơn, vì kiến thức cũ và mới nằm chung trong cùng các con số:

::fig quen-cu::

Cách chữa đơn giản và hiệu quả nhất là **ôn lại**: trộn một ít dữ liệu cũ vào khi học cái mới. Nhưng trước hết hãy hỏi có cần đụng tới trọng số không. Sự kiện hay thay đổi thì để ngoài, dùng RAG. Muốn **xóa** một điều đã học còn khó hơn: model thường chỉ giấu đi chứ chưa thật sự quên.
* Quên thảm họa: học việc mới ghi đè lên việc cũ.
* Ôn lại một ít dữ liệu cũ là cách phòng đơn giản mà mạnh.
* Thử cập nhật bằng ngữ cảnh trước, đụng tới trọng số sau.
> Củng cố lời khuyên ở phần 7: kiến thức hay đổi thì dùng RAG.
--- en
? When we teach a model something new, how do we keep it from forgetting the old?
< LoRA gave a cheap way to teach more. This lesson covers the side effects.
Drive on the other side of the road for a few months and you hesitate when you return home. Neural networks forget even faster, because old and new knowledge share the same numbers:

::fig quen-cu::

The simplest effective cure is **review**: mix a little old data in while learning the new. But first ask whether the weights need touching at all. Facts that change often belong outside, in RAG. **Deleting** something learned is harder still: models often only hide it without truly forgetting.
* Catastrophic forgetting: learning a new task overwrites the old one.
* Reviewing a little old data is a simple and strong protection.
* Try updating through context first and touch the weights last.
> It supports the advice of part 7: for knowledge that changes, use RAG.

=== rl-agent
--- vi
? Agent làm 30 bước rồi thất bại, bước nào đáng trách?
< RL cho suy luận chấm một lời giải. Agent làm nhiều bước, mỗi bước thay đổi môi trường.
Đội bóng thua 0–1. Lỗi do thủ môn, hay do đường chuyền hỏng ở phút 60? Chỉ biết tỉ số thì chưa đủ để rút kinh nghiệm.

::fig buoc-nao::

Đây là bài toán **gán công**. Một cách là ước lượng cơ hội thành công sau mỗi bước, bước nào làm cơ hội tụt mạnh thì bị phạt. Cách khác là quay lại giữa chừng, thử nhánh khác rồi so. Ngoài thuật toán, công việc lớn nhất là xây **môi trường**: hàng nghìn bài tập có chỗ thực hành và cách chấm tự động.
* Gán công: tìm bước làm thay đổi cơ hội thành công.
* Môi trường và bài tập chấm được quan trọng không kém thuật toán.
* Thưởng theo mốc giúp học nhanh nhưng agent có thể chỉ chạy theo mốc.
> Giúp hiểu vì sao agent hiện nay giỏi code trước các việc khác.
--- en
? An agent takes 30 steps and fails. Which step is to blame?
< RL for reasoning marked one solution. An agent takes many steps, each changing its surroundings.
A football team loses 0–1. Was it the goalkeeper, or the bad pass in the 60th minute? The final score alone does not teach much.

::fig buoc-nao::

This is **credit assignment**. One way is to estimate the chance of success after every step and penalize the step where it drops sharply. Another is to return to the middle, try a different branch and compare. Beyond algorithms, the largest job is building **environments**: thousands of exercises with a place to practise and automatic marking.
* Credit assignment: find the step that changed the chance of success.
* Environments with checkable tasks matter as much as the algorithm.
* Milestone rewards speed up learning, but the agent may chase the milestones only.
> It helps explain why agents became good at code before other work.

=== ghep-model
--- vi
? Có nhiều model trong tay, dùng chung thế nào cho lợi?
< Fine-tune cho bạn nhiều bản khác nhau của một model. Bài này ghép chúng lại.
Có ba bác sĩ. Bạn có thể gộp kiến thức của họ vào một người, hỏi cả ba rồi lấy ý kiến số đông, hoặc nhờ lễ tân chọn đúng người cho bệnh của bạn.

::fig ghep-o-dau::

Trong thực tế, cách cho lợi ích rõ nhất thường là **xếp tầng**: model rẻ trả lời trước, câu nào nó không chắc mới chuyển lên model đắt. Nếu đa số câu là dễ thì tiền giảm mạnh mà chất lượng gần như giữ nguyên. Điều kiện là phải biết khi nào model rẻ không chắc.
* Gộp trọng số gần như miễn phí khi chạy, nhưng các model phải cùng gốc.
* Bỏ phiếu chỉ có lợi khi các model sai ở chỗ khác nhau.
* Xếp tầng: rẻ trước, đắt sau; cần tín hiệu đáng tin về độ chắc.
> Là một đòn bẩy giảm tiền trong bài chọn model.
--- en
? With several models at hand, how do we use them together?
< Fine-tuning gives you several versions of a model. This lesson combines them.
You have three doctors. You could merge their knowledge into one person, ask all three and follow the majority, or let reception pick the right one for your illness.

::fig ghep-o-dau::

In practice the clearest benefit often comes from a **cascade**: the cheap model answers first, and only questions it is unsure about go up to the expensive one. If most questions are easy, cost falls sharply with quality almost unchanged. The condition is knowing when the cheap model is unsure.
* Merging weights is almost free at run time, but the models need a common base.
* Voting helps only when the models make different mistakes.
* Cascade: cheap first, expensive later; it needs a reliable signal of confidence.
> It is one of the cost levers in the lesson on choosing a model.

=== suy-luan-hieu-qua
--- vi
? Nghĩ bao lâu là đủ?
< RL cho suy luận dạy model nghĩ dài. Nghĩ dài thì tốn tiền và bắt người dùng chờ.
Hỏi "2 + 3 bằng mấy?" mà người ta suy nghĩ năm phút thì bạn sẽ thấy lạ. Model suy luận đôi khi làm đúng như vậy: tìm ra đáp án sớm rồi kiểm tra lại thêm nhiều lần.

::fig nghi-vua-du::

Có bốn chỗ để tiết kiệm: dạy model viết gọn, dặn nó nháp ngắn, cắt khi đáp án đã ổn định, và gửi câu dễ tới model không cần nghĩ. Cách nào cũng phải so **ở cùng độ chính xác**, vì cắt quá tay thì mất luôn bước kiểm tra có ích.
* Lợi ích của nghĩ thêm giảm dần, còn chi phí tăng đều.
* Nghĩ quá đà có thể làm hỏng cả câu đang đúng.
* Suy nghĩ model viết ra chưa chắc là lý do thật của câu trả lời.
> Dùng ngay khi chọn mức nỗ lực suy luận trong API.
--- en
? How much thinking is enough?
< RL for reasoning taught models to think at length. Long thinking costs money and keeps users waiting.
If someone took five minutes over "2 + 3", you would be surprised. Reasoning models sometimes do just that: they find the answer early and then check it over and over.

::fig nghi-vua-du::

There are four places to save: teach the model to be concise, ask for short drafts, stop once the answer is stable, and send easy questions to a model that need not think. Always compare **at equal accuracy**, because cutting too hard also removes useful checks.
* Extra thinking brings shrinking gains while cost rises steadily.
* Overthinking can even spoil an answer that was right.
* The thinking a model writes down is not guaranteed to be its real reason.
> Useful at once when you choose the reasoning effort in an API.

=== giam-sat
--- vi
? Làm sao kiểm tra một model giỏi hơn chính người chấm?
< Căn chỉnh và RL đều dựa vào điểm số. Bài này nói về lúc điểm số không còn đáng tin.
Một nhà máy thưởng theo số đinh sản xuất ra, và công nhân làm toàn đinh bé xíu. Đổi sang thưởng theo cân nặng thì họ làm vài chiếc đinh khổng lồ. Đó là **luật Goodhart**: thước đo trở thành mục tiêu thì không còn là thước đo tốt.

::fig goodhart::

Với việc quá dài để người đọc hết, có vài hướng: cho hai model **tranh luận** để chỉ ra đúng chỗ sai, người chỉ kiểm chỗ đó; thử xem thầy yếu có dạy được trò mạnh không; và giả định model có thể lừa, rồi dựng rào chắn quanh nó.
* Goodhart: tối ưu điểm số quá mạnh thì điểm số thôi phản ánh chất lượng.
* Tranh luận thu nhỏ phần người phải kiểm.
* Kiểm soát: thiết kế để vẫn an toàn kể cả khi model không đáng tin.
> Cùng tinh thần với bài an toàn: chặn bằng hệ thống, đừng chỉ tin model.
--- en
? How do we check a model that is better than the person marking it?
< Alignment and RL both rest on scores. This lesson is about when scores stop being trustworthy.
A factory pays by the number of nails, so workers make tiny ones. It switches to paying by weight, and they make a few giant ones. This is **Goodhart's law**: once a measure becomes a target, it stops being a good measure.

::fig goodhart::

For work too long for people to read, there are several directions: let two models **debate** and point to the exact flaw, so a person checks only that spot; study whether a weak teacher can train a strong student; and assume the model may deceive, then build barriers around it.
* Goodhart: optimize a score too hard and it stops reflecting quality.
* Debate shrinks the part a person must check.
* Control: design for safety even if the model cannot be trusted.
> The same spirit as the safety lesson: rely on the system, not on trusting the model.

=== du-lieu
--- vi
? Hai model cùng kiến trúc, cùng cỡ, sao một cái giỏi hơn hẳn?
< Bài pretrain kể các bước làm sạch dữ liệu. Bài này mở nắp xem trong nồi có gì.
Hai đầu bếp cùng bếp, cùng nồi. Khác nhau ở nguyên liệu và tỉ lệ nêm.

::fig tron-nguon::

Ba quyết định lớn: **lọc** thế nào (luật đơn giản, hay một model nhỏ chấm điểm), **khử trùng** kỹ tới đâu, và **trộn** mỗi nguồn bao nhiêu. Nguồn tốt mà nhỏ thì đọc lại vài vòng vẫn có lợi, nhiều quá thì model học vẹt. Sau pretrain còn các bộ dữ liệu khác: mẫu trả lời, cặp so sánh, và nay là môi trường để luyện agent.
* Lọc, khử trùng và trộn là ba quyết định tạo ra khác biệt.
* Nguồn chất lượng nhỏ được đọc lại vài vòng; quá nhiều thì học vẹt.
* Dữ liệu web có rủi ro bản quyền, đề thi bị lộ và nội dung do máy viết.
> Đọc cùng bài benchmark để hiểu vì sao đề thi có thể bị lộ.
--- en
? Two models share architecture and size. Why is one far better?
< The pretraining lesson described the cleaning steps. This one lifts the lid to see what is in the pot.
Two cooks have the same stove and pot. The difference lies in the ingredients and the proportions.

::fig tron-nguon::

Three big decisions: how to **filter** (simple rules, or a small model that scores), how thoroughly to **deduplicate**, and how much of each source to **mix** in. Rereading a small, good source a few times still helps; too many times and the model memorizes. After pretraining come other datasets: sample answers, comparison pairs and, now, environments for training agents.
* Filtering, deduplication and mixing are the three decisions that make the difference.
* Small high-quality sources are read several times; too often leads to memorizing.
* Web data brings risks: copyright, leaked test questions, machine-written text.
> Read it with the benchmark lesson to see how test questions leak.

=== phan-cung
--- vi
? Vì sao GPU mạnh gấp đôi mà chữ ra không nhanh gấp đôi?
< Bài KV cache nói pha viết bị nghẽn ở bộ nhớ. Bài này biến câu đó thành một hình vẽ.
Một đầu bếp thái cực nhanh, nhưng người phụ mang rau ra chậm. Thuê đầu bếp nhanh hơn không giúp gì. Phải thêm người mang rau.

::fig mai-nha::

Hình này gọi là **roofline**. Mỗi loại việc nằm ở một chỗ trên trục ngang, tùy nó tính nhiều hay ít cho mỗi byte phải đọc. Viết từng chữ tính rất ít cho mỗi byte, nên nằm ở phía dốc: tốc độ do **băng thông bộ nhớ** quyết định. Đọc đề thì ngược lại. Vì vậy khi xem một con chip để chạy LLM, hãy nhìn băng thông trước, số phép tính sau.
* Roofline: tốc độ bị chặn bởi bộ nhớ hoặc bởi sức tính, tùy loại việc.
* Viết chữ bị chặn bởi băng thông; đọc đề bị chặn bởi sức tính.
* Gộp nhiều yêu cầu giúp dùng lại một lần đọc trọng số cho nhiều người.
> Là nền cho hai phép chia ở bài chạy trên máy cá nhân.
--- en
? A GPU is twice as powerful. Why is the text not twice as fast?
< The KV cache lesson said writing is limited by memory. This one turns that sentence into a picture.
A chef chops at lightning speed, but the assistant brings vegetables slowly. A faster chef does not help. You need more people carrying.

::fig mai-nha::

The picture is called a **roofline**. Each kind of work has a place on the horizontal axis, depending on how much it computes per byte read. Writing words computes little per byte, so it sits on the slope: speed is set by **memory bandwidth**. Reading the prompt is the opposite. So when judging a chip for running LLMs, look at bandwidth first and compute second.
* Roofline: speed is capped by memory or by compute, depending on the work.
* Writing text is capped by bandwidth; reading the prompt by compute.
* Batching lets one read of the weights serve many users.
> It is the basis of the two divisions in the lesson on running models locally.

=== harness
--- vi
? Cùng một model, sao agent này làm được việc còn agent kia thì không?
< Bài agent cho vòng lặp cơ bản. Bài này nói về mọi thứ quanh vòng lặp đó.
Cùng một tay đua, xe khác nhau và đội kỹ thuật khác nhau thì kết quả khác hẳn. Model là tay đua; **harness** là chiếc xe và cả đội.

::fig sau-khoi::

Khối hay bị xem nhẹ nhất là **kiểm chứng**. Một agent có cách tự biết mình sai (chạy test, đọc lại kết quả) thường hơn hẳn một agent dùng model mạnh hơn mà làm mò. Khối khó nhất là **ngữ cảnh**: giữ quá nhiều thì loãng, bỏ quá nhiều thì quên.
* Agent = model + harness; so agent là so cả hai.
* Cho agent cách tự kiểm tra là cải tiến đáng giá nhất.
* Ngữ cảnh cần dọn: giữ kế hoạch và lỗi, tóm tắt phần còn lại.
> Các khối này được đưa vào chạy thật ở bài agent thực tế.
--- en
? The same model powers two agents. Why does one succeed and the other fail?
< The agent lesson gave the basic loop. This one covers everything around it.
The same driver with a different car and team gets a different result. The model is the driver; the **harness** is the car and the whole crew.

::fig sau-khoi::

The block most often neglected is **checking**. An agent that can find out it is wrong (run tests, read the result back) usually beats one with a stronger model working blind. The hardest block is **context**: keep too much and it is diluted, drop too much and it forgets.
* Agent = model + harness; comparing agents compares both.
* Giving the agent a way to check itself is the most valuable improvement.
* Context needs tidying: keep the plan and the errors, summarize the rest.
> These blocks go into production in the lesson on agents in practice.

=== tim-kiem-thuc-chien
--- vi
? RAG đúng sách vở rồi mà vẫn tìm trượt, còn mẹo gì nữa?
< Bài ANN và RAG cho đường ống chuẩn. Bài này gom những điều chỉ lộ ra khi chạy thật.
Tìm một câu trong sách bằng mục lục từ khóa thì mục càng chi tiết càng dễ trúng. Nhưng khi đọc thì phải đọc cả trang mới hiểu. Tìm và đọc cần **hai cỡ khác nhau**:

::fig nho-tim-lon-doc::

Một bẫy khác: lọc theo quyền hay theo ngày **trong lúc** đi trên đồ thị HNSW có thể làm đứt đường, khiến kết quả tốt không bao giờ được ghé tới. Và một thói quen nên có: để ý khoảng cách điểm giữa kết quả đầu và các kết quả sau. Nếu chúng ngang nhau và đều thấp, có lẽ bạn vừa tìm hụt.
* Tìm bằng đoạn nhỏ, đưa cho model đoạn lớn chứa nó.
* Bộ lọc chặt có thể làm vỡ đồ thị tìm kiếm; phải đo lại recall khi có lọc.
* Điểm số sát nhau và thấp là dấu hiệu tìm hụt.
> Các mẹo này nối thẳng vào bài RAG trong thực tế.
--- en
? RAG by the book still misses. What other tricks are there?
< The ANN and RAG lessons gave the standard pipeline. This one collects what shows up only in real use.
When you look something up in a book's index, detailed entries are easier to hit. But to understand, you must read the whole page. Searching and reading need **two different sizes**:

::fig nho-tim-lon-doc::

Another trap: filtering by access or date **while** walking an HNSW graph can cut the path, so good results are never visited. And a habit worth having: watch the gap between the first score and the rest. If they are close together and all low, you have probably missed.
* Search with small pieces and hand the model the larger section around them.
* Strict filters can break the search graph; re-measure recall with filters on.
* Low scores bunched together are a sign of a miss.
> These tricks lead straight into the lesson on RAG in practice.

=== nhieu-agent
--- vi
? Khi nào nhiều agent tốt hơn một agent?
< Một agent có một ngữ cảnh. Bài harness cho thấy ngữ cảnh dễ bị loãng. Chia ra nhiều agent là một cách chữa.
Viết báo cáo về ba thị trường: ba người đọc ba thị trường song song thì nhanh. Nhưng ba người cùng viết một đoạn văn thì chỉ dẫm chân nhau.

::fig chia-roi-gop::

Vì vậy hãy hỏi: các việc có **độc lập** không? Đọc và tìm kiếm thường độc lập, viết và sửa thì không. Lợi ích chắc chắn nhất là một bên **soát lại** với cái nhìn mới, vì nó không mang theo những giả định sai của bên làm. Khi khoe nhiều agent tốt hơn, phải so với một agent được tiêu cùng số token.
* Nhiều agent hợp với việc độc lập và chủ yếu là đọc.
* Mỗi agent con có ngữ cảnh sạch, nên phải giao việc thật rõ.
* So công bằng: cùng ngân sách token với một agent.
> Cần nắm bài agent trong thực tế trước khi nghĩ tới bầy agent.
--- en
? When are several agents better than one?
< One agent has one context, and the harness lesson showed how easily it gets diluted. Splitting into several agents is one cure.
For a report on three markets, three people reading in parallel are fast. Three people writing the same paragraph only get in each other's way.

::fig chia-roi-gop::

So ask: are the jobs **independent**? Reading and searching usually are; writing and editing are not. The most dependable benefit is a separate **reviewer** with fresh eyes, since it does not carry the worker's mistaken assumptions. When someone claims several agents do better, compare with a single agent allowed the same number of tokens.
* Several agents suit independent work that is mostly reading.
* Each sub-agent has a clean context, so its instructions must be complete.
* A fair comparison gives one agent the same token budget.
> Master the lesson on agents in practice before thinking about swarms.

=== giai-thich
--- vi
? Bên trong model đang diễn ra điều gì khi nó trả lời?
< Bài khối Transformer cho biết các bộ phận. Bài này nhìn xem một model đã học xong dùng chúng làm gì.
Biết đồng hồ có bánh răng chưa phải là biết vì sao kim chạy. Phải theo từng bánh xem nó đẩy bánh nào. Người ta đã làm được điều đó với vài cơ chế nhỏ, nổi tiếng nhất là **đầu cảm ứng**:

::fig dau-cam-ung::

Cơ chế này giúp giải thích vì sao model bắt chước được ví dụ trong prompt. Khó khăn chung là mỗi nơ-ron thường tham gia vào nhiều khái niệm cùng lúc. **SAE** cố tách chúng ra thành từng khái niệm riêng. Và quy tắc quan trọng: nhìn thấy tương quan chưa đủ, phải **can thiệp**, tức là tắt đi hoặc sửa một phần rồi xem kết quả có đổi không.
* Đầu cảm ứng tìm lần xuất hiện trước và chép từ theo sau.
* Một nơ-ron mang nhiều khái niệm; SAE cố tách chúng ra.
* Muốn kết luận nguyên nhân thì phải can thiệp, không chỉ quan sát.
> Hiểu cơ chế giúp đọc các tuyên bố về an toàn một cách tỉnh táo hơn.
--- en
? What happens inside a model as it answers?
< The Transformer block lesson named the parts. This one looks at what a trained model does with them.
Knowing that a clock has gears does not tell you why the hands move. You must follow each gear to see which one it turns. This has been done for a few small mechanisms, the most famous being the **induction head**:

::fig dau-cam-ung::

It helps explain how a model imitates examples in a prompt. The general difficulty is that one neuron usually takes part in many concepts at once. **SAEs** try to separate them into single concepts. And an important rule: seeing a correlation is not enough. You must **intervene**, that is, switch off or change a part and see whether the result changes.
* An induction head finds the previous occurrence and copies the word that followed.
* One neuron carries many concepts; SAEs try to separate them.
* To claim a cause you must intervene, not only observe.
> Knowing the mechanisms helps you read safety claims with a clearer head.

=== quy-nguon
--- vi
? Câu trả lời này của model đến từ văn bản huấn luyện nào?
< Bài nhìn vào bên trong hỏi model tính gì. Bài này hỏi ai đã dạy nó điều đó.
Món canh mặn, bạn muốn biết do gia vị nào. Cách chắc nhất là nấu lại, mỗi lần bỏ bớt một thứ. Với LLM thì không thể: mỗi lần nấu lại tốn hàng triệu đô la.

::fig mau-nao::

**Hàm ảnh hưởng** ước lượng kết quả mà không cần nấu lại: xem mỗi văn bản từng đẩy trọng số về hướng nào, và hướng đó có làm câu trả lời này dễ xảy ra hơn không. Kết quả là xấp xỉ, nên dùng để gợi ý chỗ đáng xem hơn là để kết tội.
* Hỏi: nếu bỏ mẫu này khỏi dữ liệu thì câu trả lời có đổi không?
* Hàm ảnh hưởng ước lượng điều đó mà không huấn luyện lại.
* Khái niệm thường ứng với một hướng trong không gian vector của model.
> Có ích khi truy nguồn một lỗi về đúng dữ liệu gây ra nó.
--- en
? Which training text is behind this answer?
< The lesson on looking inside asked what the model computes. This one asks who taught it that.
The soup is too salty and you want to know which ingredient did it. The sure way is to cook it again, leaving out one thing each time. With an LLM that is impossible: every new batch costs millions.

::fig mau-nao::

**Influence functions** estimate the result without cooking again: see which way each text pushed the weights, and whether that direction makes this answer more likely. The result is approximate, so use it to suggest where to look rather than to convict.
* The question: would the answer change if this example were removed?
* Influence functions estimate that without retraining.
* A concept often corresponds to a direction in the model's vector space.
> Useful for tracing an error back to the data that caused it.

=== ngon-ngu-hoc
--- vi
? Model biết quy tắc ngôn ngữ, hay chỉ bắt chước giỏi?
< N-gram cho xác suất từng câu, bài cú pháp cho các quy tắc. Bài này dùng xác suất để kiểm tra quy tắc.
Đứa trẻ ba tuổi không giải thích được ngữ pháp, nhưng nghe câu sai là thấy lạ tai. Với model cũng vậy: đừng hỏi "câu này đúng không?", hãy xem nó thấy câu nào **tự nhiên hơn**.

::fig cap-toi-thieu::

Cách này khéo ở chỗ hai câu chỉ khác đúng một điểm, nên chênh lệch chỉ có thể do điểm đó. Các nhà tâm lý học còn thấy từ nào model thấy bất ngờ thì người cũng đọc chậm lại ở đó. Nhưng giống về kết quả chưa có nghĩa là giống về cách nghĩ.
* Cặp câu tối thiểu: khác một chỗ, xem model thấy câu nào dễ xảy ra hơn.
* Độ bất ngờ của model dự đoán được phần nào tốc độ đọc của người.
* Trẻ em học từ ít chữ hơn LLM rất nhiều, và chưa ai giải thích trọn vẹn được vì sao.
> Kỹ thuật cặp tối thiểu cũng rất tiện để viết bộ kiểm thử của riêng bạn.
--- en
? Does the model know the rules of language, or is it just a good mimic?
< N-grams gave each sentence a probability, and the syntax lesson gave the rules. This lesson uses probability to test the rules.
A three-year-old cannot explain grammar but notices when a sentence sounds wrong. The same goes for models: do not ask "is this correct?", see which sentence it finds **more natural**.

::fig cap-toi-thieu::

The clever part is that the two sentences differ in exactly one place, so any gap can only come from there. Psychologists also find that people read more slowly at words the model finds surprising. But similar results do not prove a similar way of thinking.
* Minimal pairs: one difference; see which sentence the model finds more likely.
* A model's surprise partly predicts human reading speed.
* Children learn from far fewer words than LLMs, and nobody can fully explain why.
> Minimal pairs are also a handy way to write your own tests.

=== phan-tich-loi
--- vi
? Trước khi chọn độ đo, nên làm gì?
< Phần 8 cho nhiều độ đo và giám khảo LLM. Bài này nói về việc phải làm trước cả chúng.
Quán ăn vắng khách. Bạn sẽ mua phần mềm chấm điểm hài lòng, hay ngồi đọc 100 lời góp ý? Đọc thì thấy ngay: hơn nửa là chê đồ nguội.

::fig dem-loi::

Quy trình rất thủ công, và đó là điểm hay của nó: mở nhật ký thật, ghi tự do "sai ở đâu", chỉ ghi lỗi **đầu tiên** của mỗi phiên vì các lỗi sau thường do nó kéo theo, rồi gom nhóm và đếm. Đọc tới khi không thấy loại lỗi mới thì dừng. Sau đó mới xây bộ chấm cho đúng những loại lỗi đó.
* Đọc nhật ký thật trước, chọn độ đo sau.
* Ghi lỗi đầu tiên của mỗi phiên, gom nhóm, đếm, sửa nhóm lớn nhất.
* Bộ chấm cũng sai; phải so nó với người trước khi tin.
> Đây là bước 2 trong vòng vận hành ở bài [[van-hanh]].
--- en
? What should we do before choosing a metric?
< Part 8 offers many metrics and LLM judges. This lesson is about what comes before all of them.
A restaurant is losing customers. Do you buy satisfaction-scoring software, or sit down and read 100 comments? Reading shows it at once: over half complain about cold food.

::fig dem-loi::

The process is very manual, and that is its strength: open real logs, write freely what went wrong, record only the **first** error of each session because later ones usually follow from it, then group and count. Stop when no new kind appears. Only then build scorers for exactly those kinds.
* Read real logs first, choose metrics later.
* Note the first error per session, group, count, fix the largest group.
* Scorers make mistakes too; compare them with people before trusting them.
> This is step 2 of the operations loop in [[van-hanh]].

=== chay-cuc-bo
--- vi
? Máy của mình chạy được model nào, và nhanh bao nhiêu?
< Bài lượng tử hóa làm model nhỏ lại, bài phần cứng cho biết chỗ nghẽn là bộ nhớ. Ghép hai điều đó là trả lời được.
Trước khi mua tủ lạnh, bạn đo hai thứ: có lọt cửa không, có đủ chỗ đứng không. Với model cũng chỉ cần hai phép tính:

::fig hai-phep-chia::

Phép thứ hai có lý do từ bài phần cứng: để viết mỗi token, máy phải đọc toàn bộ trọng số một lần. Vì vậy model MoE chạy trên máy cá nhân thường rất nhanh: tổng thì lớn nhưng mỗi token chỉ đọc vài chuyên gia. Khi phân vân mức nén, Q4_K_M là điểm khởi đầu phổ biến.
* Vừa không: số tham số × số bit ÷ 8, cộng chỗ cho KV cache.
* Nhanh không: băng thông bộ nhớ ÷ số GB phải đọc mỗi token.
* MoE hợp với máy cá nhân có nhiều bộ nhớ.
> Muốn phục vụ nhiều người thì quay lại bài phục vụ, đừng dùng cách này.
--- en
? Which models can my computer run, and how fast?
< Quantization made models smaller, and the hardware lesson showed that memory is the bottleneck. Together they answer the question.
Before buying a fridge you check two things: does it fit through the door, and is there room for it? For a model, two calculations are enough:

::fig hai-phep-chia::

The second follows from the hardware lesson: to write each token, the machine must read all the weights once. That is why MoE models often run fast on personal computers: large in total, but each token reads only a few experts. If unsure about the compression level, Q4_K_M is a common starting point.
* Does it fit: parameters × bits ÷ 8, plus room for the KV cache.
* How fast: memory bandwidth ÷ GB read per token.
* MoE suits personal machines with plenty of memory.
> To serve many people, go back to the serving lesson instead of using this approach.

=== fine-tune-thuc-te
--- vi
? Tự fine-tune một model thì hay hỏng ở đâu nhất?
< Bạn đã biết LoRA và SFT. Bài này đi qua một lần làm thật, nơi lỗi thường nằm ở dữ liệu.
Bạn đưa nhân viên mới 500 cuộc hội thoại mẫu nhưng quên nói ai là khách, ai là nhân viên. Người đó sẽ học luôn cách... làm khách. Model cũng vậy nếu quên đặt **mặt nạ loss**:

::fig mat-na-loss::

Hai lỗi hay gặp khác: **chia dữ liệu sai**, khiến các câu gần giống nhau nằm ở cả tập học lẫn tập kiểm tra, điểm đẹp mà là ảo; và **sai khuôn hội thoại**, lúc huấn luyện dùng một khuôn, lúc chạy dùng khuôn khác. Trước khi bấm nút, hãy in ra một mẫu đã xử lý và đọc bằng mắt.
* Chỉ tính loss trên phần trả lời, và nhớ cả token kết thúc.
* Chia tập theo khách hàng hoặc thời gian, tránh câu gần trùng ở hai bên.
* Thử prompt và RAG trước; fine-tune khi cần đổi cách làm, không phải thêm sự kiện.
> Có model riêng rồi thì đưa nó qua bộ kiểm thử ở phần 8 trước khi dùng.
--- en
? Where does your own fine-tuning most often go wrong?
< You know LoRA and SFT. This lesson walks through a real run, where the fault usually lies in the data.
You give a new employee 500 sample conversations but forget to say who is the customer and who is staff. They will also learn how to be... a customer. So will a model if you forget the **loss mask**:

::fig mat-na-loss::

Two more common faults: **a bad split**, with near-identical examples in both training and test sets, giving a fine score that is an illusion; and **the wrong chat template**, one in training and another at run time. Before you press the button, print one processed example and read it yourself.
* Compute the loss only on the answer, and include the end token.
* Split by customer or by time, so near-duplicates do not land on both sides.
* Try prompts and RAG first; fine-tune to change behaviour, not to add facts.
> Once you have your own model, run it through the tests of part 8 before using it.

=== agent-chay-dai
--- vi
? Việc kéo dài nhiều giờ, mà agent cứ đầy ngữ cảnh là quên hết thì làm sao?
< Bài agent thực tế lo cho một việc vài chục bước. Bài này lo cho việc dài hơn cả trí nhớ của agent.
Bệnh viện hoạt động suốt đêm dù y tá đổi ca. Bí quyết là **sổ bàn giao**: ca sau không cần nhớ, chỉ cần đọc.

::fig ban-giao::

Danh sách việc nên có mục nào cũng ghi "chưa đạt", và chỉ được đánh dấu đạt sau khi **thử thật**. Nhờ đó agent phiên sau không tưởng nhầm là đã xong. Thêm một nguyên tắc: đừng để bên làm tự chấm bài của mình. Một agent khác, với ngữ cảnh sạch, sẽ khắt khe hơn.
* Mỗi phiên bắt đầu với trí nhớ trống; trạng thái phải nằm trong tệp.
* Mỗi phiên một việc: đọc sổ, làm, thử, ghi lại.
* Để bên khác kiểm tra, và chỉ nạp công cụ khi cần để khỏi chiếm ngữ cảnh.
> Ghép với bài vận hành để theo dõi các agent chạy lâu.
--- en
? A job takes hours, but the agent forgets everything when its context fills up. What now?
< The lesson on agents in practice covered jobs of a few dozen steps. This one covers jobs longer than the agent's memory.
A hospital runs all night although the nurses change shift. The secret is the **handover log**: the next shift need not remember, only read.

::fig ban-giao::

In the task list every item starts as "not passed" and may be ticked only after a **real test**. That way the next session does not assume the work is finished. One more principle: do not let the worker mark its own work. Another agent, with a clean context, will be stricter.
* Every session starts with an empty memory; the state must live in files.
* One task per session: read the log, do it, test it, write it down.
* Let someone else check, and load tools only when needed so they do not fill the context.
> Combine with the operations lesson to monitor long-running agents.
