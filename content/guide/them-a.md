=== khai-quat
--- vi
? Vì sao model có nhiều tham số hơn dữ liệu mà không chỉ học vẹt?
< Bài tối ưu cho biết cách giảm loss trên dữ liệu đã thấy. Bài này hỏi vì sao model vẫn đúng trên dữ liệu chưa thấy.
Một học sinh thuộc lòng 100 bài toán có thể trượt bài thứ 101. Sách cũ nói model càng to càng dễ rơi vào cảnh đó. Thực tế thì chỉ đúng một nửa:

::fig hai-lan-xuong::

Khi model vừa đủ sức thuộc lòng, nó chỉ có **một** cách để khớp mọi điểm, và cách đó thường vặn vẹo. Khi model to hơn nhiều, có vô số cách khớp, và quá trình huấn luyện thường nghiêng về cách trơn tru, đơn giản. Đó là một lời giải thích phổ biến, chưa phải câu trả lời cuối cùng.
* Double descent: lỗi tăng tới đỉnh khi model vừa đủ thuộc lòng, rồi giảm tiếp khi model to hơn.
* Grokking: có khi model thuộc lòng trước, rất lâu sau mới hiểu quy luật.
* Nhiều lời giải thích vẫn còn tranh cãi; bài này ghi rõ mảnh nào đã chắc.
> Ý này giúp hiểu vì sao người ta dám phóng to model trong bài pretrain.
--- en
? Why does a model with more parameters than data not simply memorize?
< The optimization lesson showed how to lower the loss on data already seen. This one asks why the model is still right on data it has not seen.
A student who memorizes 100 maths problems may fail number 101. Old textbooks say larger models fall into this trap more easily. In reality that is only half true:

::fig hai-lan-xuong::

When a model is just able to memorize, there is only **one** way to fit every point, and it is usually contorted. When it is much larger there are countless ways, and training tends to land on a smooth, simple one. That is a common explanation, not the final word.
* Double descent: error peaks when the model can just memorize, then falls again as it grows.
* Grokking: sometimes a model memorizes first and understands the rule much later.
* Many explanations are still debated; the lesson marks which parts are firm.
> This helps explain why people dared to scale models up in the pretraining lesson.

=== lich-su
--- vi
? NLP đã hai lần hứa quá lời, ta học được gì từ đó?
< Bài bản đồ cho khung các thời kỳ. Bài này kể vì sao ngành phải đổi hướng.
Năm 1954, một máy tính dịch được vài chục câu tiếng Nga, và báo chí viết rằng vài năm nữa là xong. Mười hai năm sau, một báo cáo của chính phủ Mỹ kết luận tiến bộ quá chậm, và tiền bị cắt.

::fig hai-mua-dong::

Chuyện lặp lại với hệ chuyên gia trong thập niên 1980. Cả hai lần cùng một khuôn: chạy tốt trong **thế giới nhỏ**, suy ra sẽ tốt ở mọi nơi, rồi vấp phải vô số trường hợp hiếm. Vì vậy khi đọc một thông cáo, hãy hỏi: nó đã thử ngoài phạm vi demo chưa?
* Demo chạy tốt trong phạm vi hẹp không nói lên gì nhiều về thế giới thật.
* Ý tưởng tốt có thể phải chờ hàng chục năm mới có đủ dữ liệu và máy.
* Người ta dễ tin máy hiểu mình, từ thời ELIZA năm 1966.
> Cách đọc hoài nghi này sẽ dùng lại ở bài benchmark.
--- en
? NLP overpromised twice. What do we learn from that?
< The map lesson gave the eras. This one tells why the field had to change direction.
In 1954 a computer translated a few dozen Russian sentences, and newspapers wrote that the job would be done in a few years. Twelve years later a US government report concluded that progress was too slow, and funding was cut.

::fig hai-mua-dong::

It happened again with expert systems in the 1980s. Both times the pattern was the same: success in a **small world**, the claim that it would work everywhere, then a collision with countless rare cases. So when you read an announcement, ask: has it been tried outside the demo?
* A demo that works in a narrow setting says little about the real world.
* Good ideas may wait decades for enough data and computing power.
* People readily believe a machine understands them, ever since ELIZA in 1966.
> You will use this sceptical reading again in the benchmark lesson.

=== mo-hinh-sinh
--- vi
? Ngoài cách viết từng từ, máy còn tạo ra thứ mới bằng cách nào?
< Bài xác suất cho thấy LLM học một phân phối. Có nhiều cách học phân phối khác nhau.
Hãy giao cho bốn họa sĩ cùng một việc: vẽ một con mèo chưa ai từng thấy.

::fig bon-cach-ve::

- **Tự hồi quy**: vẽ từng mảnh, mảnh sau dựa vào mảnh trước. Đây là cách của GPT.
- **VAE**: học cách tóm ảnh thành một mã ngắn rồi vẽ lại từ mã. Muốn ảnh mới thì bịa ra một mã mới.
- **GAN**: một người vẽ giả, một người soi. Cả hai cùng giỏi lên.
- **Khuếch tán**: bắt đầu từ một mớ nhiễu, xóa bớt nhiễu từng chút cho tới khi hiện ra con mèo.
* Mọi mô hình sinh đều học một phân phối, chỉ khác đường đi.
* GAN khó dùng cho chữ vì chữ rời rạc, không nhích từng chút được.
* Khuếch tán là cách phổ biến để sinh ảnh và đang được thử cho chữ.
> Ý khuếch tán quay lại ở bài mô hình ngôn ngữ khuếch tán.
--- en
? Besides writing word by word, how else can a machine create something new?
< The probability lesson showed that an LLM learns a distribution. There are several ways to learn one.
Give four painters the same job: draw a cat nobody has ever seen.

::fig bon-cach-ve::

- **Autoregressive**: draw piece by piece, each based on the previous ones. This is GPT's way.
- **VAE**: learn to summarize a picture as a short code and redraw it from the code. For a new picture, invent a new code.
- **GAN**: one forges, the other inspects. Both keep improving.
- **Diffusion**: start from pure noise and remove a little at a time until a cat appears.
* Every generative model learns a distribution; only the route differs.
* GANs struggle with text because words are discrete and cannot be nudged slightly.
* Diffusion is a common way to generate images and is being tried for text.
> Diffusion returns in the lesson on diffusion language models.

=== bandit
--- vi
? Nên dùng cái đang tốt nhất, hay thử cái còn chưa biết rõ?
< Bài xác suất dạy đo độ chắc chắn. Bài này dùng nó để ra quyết định.
Gần nhà có một quán quen ngon 8 điểm và một quán mới chưa ai thử. Đi mãi quán quen thì có thể bỏ lỡ một quán 9 điểm. Thử quán mới mãi thì ăn dở nhiều bữa.

::fig ba-may::

**UCB** giải bằng một quy tắc gọn: chọn thứ có **khả năng tốt nhất còn hợp lý**. Quán ít thử thì còn nhiều hy vọng, nên được thử. Thử vài lần thấy dở thì hy vọng co lại, và ta tự thôi. **Thompson sampling** làm việc tương tự bằng cách bốc thăm theo mức tin tưởng.
* Bài toán gốc: cân bằng giữa dùng cái tốt đã biết và thử cái chưa rõ.
* UCB chọn thứ có đỉnh khoảng tin cậy cao nhất.
* Đo bằng hối tiếc: đã mất bao nhiêu so với việc luôn chọn đúng.
> Dùng lại khi thử nghiệm A/B, chọn prompt, và định tuyến giữa các model.
--- en
? Should we use what works best so far, or try what we know little about?
< The probability lesson taught us to measure certainty. This one uses it to decide.
Near home there is a familiar restaurant you rate 8 and a new one nobody has tried. Always going to the first may cost you a 9. Always trying new ones means many bad meals.

::fig ba-may::

**UCB** solves this with a short rule: pick the option with the **best still-plausible value**. A place tried rarely still holds hope, so it gets a visit. After a few poor meals the hope shrinks and we stop by ourselves. **Thompson sampling** does something similar by drawing lots according to belief.
* The core problem: balance using what is known to be good with trying what is uncertain.
* UCB picks the option whose confidence bar reaches highest.
* It is measured by regret: how much was lost compared with always choosing right.
> Used again in A/B tests, prompt selection and routing between models.

=== hmm-crf
--- vi
? Làm sao gán nhãn cho từng từ khi nhãn của từ này phụ thuộc từ bên cạnh?
< N-gram cho xác suất từ này theo sau từ kia, phân loại cho nhãn của cả câu. Bài này gán nhãn cho từng từ và để các nhãn ảnh hưởng nhau.
"Lan sống ở Huế." "Lan" là người hay là hoa lan? Từ "sống ở" phía sau giúp quyết định. Nhãn không đứng một mình.

::fig luoi-nhan::

Thử mọi cách gán thì quá nhiều. **Viterbi** nhận ra: ở mỗi từ, với mỗi nhãn, chỉ cần nhớ **đường tốt nhất tới đó**. Mọi đường kém hơn bỏ luôn, vì phần đi tiếp giống nhau. Giống tìm đường: nếu cách nhanh nhất tới Huế đi qua Đà Nẵng thì đoạn tới Đà Nẵng cũng phải là đoạn nhanh nhất.
* HMM kể chuyện nhãn sinh ra từ; CRF học thẳng cách chấm điểm cả dãy nhãn.
* Viterbi giữ đường tốt nhất tới mỗi nhãn, nên không phải thử mọi đường.
* Nhãn BIO đánh dấu đầu, trong và ngoài một tên.
> Quy hoạch động kiểu này còn gặp ở nhận dạng tiếng nói và phân tích cú pháp.
--- en
? How do we label each word when its label depends on its neighbours?
< N-grams told us which word follows which, and classification labelled a whole text. Here we label every word and let the labels influence each other.
"Paris lives in London." Is Paris a person or a place? The words "lives in" help decide. Labels do not stand alone.

::fig luoi-nhan::

Trying every combination is too much. **Viterbi** notices that at each word, for each label, we only need the **best path so far**. Worse paths can be dropped, because what follows is the same. It is like route planning: if the fastest way to Rome passes through Milan, the part up to Milan must be the fastest too.
* An HMM tells how labels generate words; a CRF learns directly to score a whole label sequence.
* Viterbi keeps the best path to each label, so it need not try them all.
* BIO tags mark the beginning, inside and outside of a name.
> The same dynamic programming appears in speech recognition and parsing.

=== chu-de
--- vi
? Có 100.000 bài báo không nhãn, làm sao biết chúng nói về những gì?
< Phân loại cần nhãn có sẵn. Bài này tìm ra các nhóm khi không có nhãn nào.
Hãy đoán một bài báo có các từ "bàn thắng, hợp đồng, tài trợ" viết về gì. Bạn sẽ nói: vừa bóng đá vừa kinh doanh. **LDA** cũng coi mỗi bài là một **hỗn hợp**, không ép vào một ngăn.

::fig tron-chu-de::

Máy bắt đầu bằng cách gán chủ đề ngẫu nhiên cho từng từ, rồi sửa dần theo hai câu hỏi: bài này đang nghiêng về chủ đề nào, và chủ đề nào hay dùng từ này? Lặp nhiều lần, các từ hay đi cùng nhau tự gom lại.
* Mỗi văn bản là hỗn hợp chủ đề, mỗi chủ đề là một danh sách từ có trọng số.
* Máy không đặt tên chủ đề; người đọc các từ rồi đặt.
* Cách hiện đại (BERTopic) gom cụm vector câu rồi mới tìm từ đại diện.
> Dùng khi cần nhìn tổng quan một kho chữ trước khi quyết định làm gì.
--- en
? With 100,000 unlabelled articles, how do we learn what they are about?
< Classification needs labels. This lesson finds the groups when there are none.
Guess the subject of an article containing "goal, contract, sponsor". You would say: partly football, partly business. **LDA** also treats each article as a **mixture** and does not force it into one box.

::fig tron-chu-de::

The machine starts by giving every word a random topic, then corrects itself with two questions: which topics does this article lean toward, and which topic often uses this word? After many rounds, words that keep company gather by themselves.
* Every text is a mix of topics; every topic is a weighted list of words.
* The machine does not name topics; people do, after reading the words.
* The modern way (BERTopic) clusters sentence vectors first and then finds typical words.
> Useful for an overview of a text collection before deciding what to do with it.

=== cu-phap
--- vi
? Cùng một câu mà hiểu được hai nghĩa, máy phân biệt bằng cách nào?
< Bài gán nhãn chuỗi coi câu là một hàng từ. Bài này coi câu là một cái cây.
"Tôi thấy người đàn ông bằng ống nhòm." Ai cầm ống nhòm? Không từ nào thay đổi, chỉ có cách **nối** các từ thay đổi:

::fig ong-nhom::

Phân tích cú pháp là tìm ra các mối nối đó. Có hai cách vẽ: chia câu thành cụm lồng nhau, hoặc nối thẳng từ này với từ nó phụ thuộc. LLM không vẽ cây ra, nhưng nghiên cứu cho thấy bên trong nó có dấu vết của cấu trúc này. Và khi bắt LLM xuất JSON đúng cú pháp, ta dùng lại chính công cụ văn phạm.
* Câu có cấu trúc cây; nối khác nhau thì nghĩa khác nhau.
* CKY tìm cây tốt nhất bằng cách ghép dần từ đoạn ngắn tới đoạn dài.
* Văn phạm ngày nay dùng nhiều nhất để ép đầu ra đúng định dạng.
> Gặp lại ở phần đầu ra có cấu trúc của bài giải mã.
--- en
? When one sentence has two meanings, how does a machine tell them apart?
< The sequence labelling lesson saw a sentence as a row of words. This one sees it as a tree.
"I saw the man with binoculars." Who has the binoculars? No word changes, only the way the words are **attached**:

::fig ong-nhom::

Parsing means finding those attachments. There are two ways to draw them: nested phrases, or direct links from each word to the one it depends on. LLMs draw no trees, yet studies find traces of this structure inside them. And when we force an LLM to output valid JSON, we use the same grammar tools.
* Sentences have a tree structure; different attachments give different meanings.
* CKY finds the best tree by combining short spans into longer ones.
* Today grammars are used most to force output into a valid format.
> You will see this again under structured output in the decoding lesson.

=== dich-may
--- vi
? Không ai cho biết từ nào dịch thành từ nào, máy tự tìm ra được không?
< N-gram đếm từ trong một ngôn ngữ. Bài này đếm từ giữa hai ngôn ngữ.
Bạn có nhiều cặp câu đã dịch sẵn, nhưng không có từ điển:

::fig can-tu::

Đây là chuyện con gà quả trứng: biết từ nào khớp từ nào thì đếm được bản dịch; biết bản dịch thì đoán được từ nào khớp. **EM** phá vòng luẩn quẩn bằng cách cứ đoán đại, rồi luân phiên sửa hai bên. "Con" và "the" đi cùng nhau ở mọi câu, nên cặp này mạnh lên, và "mèo" phải khớp với "cat".
* IBM Model 1 học bảng dịch từng từ chỉ từ các cặp câu.
* EM: đoán phần bị ẩn, cập nhật, lặp lại cho tới khi ổn định.
* Căn chỉnh từ là tổ tiên của attention trong dịch máy.
> So với bài seq2seq để thấy attention làm cùng việc này nhưng học trọn trong một mạng.
--- en
? Nobody says which word translates which. Can a machine work it out?
< N-grams counted words within one language. This lesson counts words across two.
You have many pairs of translated sentences but no dictionary:

::fig can-tu::

It is a chicken-and-egg problem: if we knew the matches we could count translations; if we knew the translations we could guess the matches. **EM** breaks the circle by guessing anything, then correcting each side in turn. "Le" and "the" appear together every time, so that pair grows stronger, and "chat" must match "cat".
* IBM Model 1 learns a word translation table from sentence pairs alone.
* EM: guess the hidden part, update, repeat until stable.
* Word alignment is the ancestor of attention in translation.
> Compare with the seq2seq lesson, where attention does the same job inside one network.

=== trich-xuat
--- vi
? Làm sao biến một đống văn bản thành bảng dữ liệu lọc và đếm được?
< Bài gán nhãn chuỗi tìm ra tên người, tên nơi chốn. Bài này nối chúng thành sự kiện.
Một phòng pháp chế có 5.000 bản tin nhân sự. Không ai đọc hết được, nhưng ai cũng tra được một bảng.

::fig chu-thanh-bang::

Việc này gồm nhiều bước nhỏ: tìm tên, xác định "bà ấy" là ai, tìm quan hệ, rồi điền vào bảng. Trước đây mỗi bước là một model riêng. Nay thường giao cho LLM kèm khuôn JSON. Nhớ một điều: yêu cầu LLM **chép kèm câu gốc** cho mỗi ô, để kiểm tra được nó có bịa hay không.
* Trích xuất biến văn bản tự do thành dữ liệu có cấu trúc.
* Chuỗi bước: tìm tên, nối đại từ, tìm quan hệ, điền bảng.
* Khi dùng LLM, yêu cầu trích câu gốc để kiểm chứng từng ô.
> Đây là một trong những việc doanh nghiệp giao cho LLM nhiều nhất.
--- en
? How do we turn piles of text into a table we can filter and count?
< Sequence labelling found the names of people and places. This lesson links them into events.
A legal department has 5,000 staff announcements. Nobody can read them all, but anyone can search a table.

::fig chu-thanh-bang::

The job has several small steps: find names, work out who "she" is, find the relation, fill the table. Each used to be a separate model. Now it usually goes to an LLM with a JSON template. One thing to remember: make the LLM **quote the source sentence** for every cell, so you can check that nothing is invented.
* Extraction turns free text into structured data.
* The steps: find names, resolve pronouns, find relations, fill the table.
* With an LLM, demand the source sentence so that each cell can be verified.
> This is among the jobs companies give LLMs most often.

=== hoi-dap
--- vi
? Trước ChatGPT, máy trả lời câu hỏi và trò chuyện bằng cách nào?
< Bạn đã biết phân loại văn bản và tìm kiếm bằng BM25. Ba ứng dụng trong bài này ghép hai thứ đó lại.
Tổng đài tự động ngày xưa hỏi "Bạn muốn đi đâu?", "Ngày nào?". Phía sau nó là một dây chuyền rõ ràng:

::fig ba-ung-dung::

LLM gộp mọi ô thành một model, nhưng các ô không biến mất. RAG vẫn là "tìm đoạn, đọc, trả lời". Trợ lý đặt lịch vẫn phải nhớ "đã biết ngày, chưa biết giờ". Khi trợ lý hỏng, nghĩ theo từng ô giúp bạn biết hỏng ở đâu.
* Hỏi đáp là tìm rồi đọc; đây là tiền thân trực tiếp của RAG.
* Tóm tắt có hai kiểu: chọn câu có sẵn, hoặc viết câu mới.
* Hội thoại theo việc cần nhớ trạng thái: đã biết gì, còn thiếu gì.
> So với bài RAG và bài agent để thấy các ô này quay lại.
--- en
? Before ChatGPT, how did machines answer questions and hold conversations?
< You know text classification and BM25 search. The three applications here combine them.
An old automated phone line asked "Where are you travelling?" and "On which day?". Behind it stood a clear pipeline:

::fig ba-ung-dung::

LLMs fold all the boxes into one model, but the boxes do not vanish. RAG is still "find a passage, read, answer". A booking assistant must still remember "day known, time unknown". When an assistant fails, thinking box by box tells you where.
* Question answering is find, then read; it is the direct ancestor of RAG.
* Summaries come in two kinds: picking existing sentences or writing new ones.
* Task dialogue needs a state: what is known and what is missing.
> Compare with the RAG and agent lessons to see these boxes return.

=== da-ngu
--- vi
? Model học chủ yếu bằng tiếng Anh, sao vẫn giỏi tiếng Việt?
< Bài tokenization cho thấy tiếng Việt bị cắt vụn hơn. Bài ba họ Transformer cho thấy cách model học. Giờ xem một model học nhiều ngôn ngữ cùng lúc.
Người biết nấu ăn bằng tiếng Việt học thêm tiếng Pháp thì không phải học nấu lại. Kiến thức nằm ở **ý**, không nằm ở chữ.

::fig chung-khong-gian::

Model đa ngữ cũng dần xếp các từ cùng nghĩa lại gần nhau, nhờ những thứ chung giữa các ngôn ngữ: con số, tên riêng, câu dịch, cấu trúc giống nhau. Vì vậy dạy một việc bằng tiếng Anh thì tiếng Việt cũng được hưởng, dù thường kém hơn một chút. Ngôn ngữ ít dữ liệu vẫn thiệt: tốn token hơn và thiếu kiến thức địa phương.
* Model đa ngữ dùng chung một không gian nghĩa cho nhiều ngôn ngữ.
* Tiếng Việt cần chuẩn hóa Unicode, và một từ có thể gồm nhiều tiếng.
* Luôn tự đo trên tiếng Việt; điểm tiếng Anh không bảo đảm gì.
> Dùng khi chọn embedding và model cho sản phẩm tiếng Việt.
--- en
? A model learns mostly from English. Why is it still good at other languages?
< The tokenization lesson showed that some languages are cut into smaller pieces, and the model-family lesson showed how models learn. Now one model learns many languages at once.
Someone who can cook and then learns French does not have to learn cooking again. Knowledge lives in the **ideas**, not in the words.

::fig chung-khong-gian::

Multilingual models gradually place words of the same meaning near each other, helped by what languages share: numbers, names, translated sentences, similar structure. So a skill taught in English carries over to Vietnamese, usually with some loss. Languages with little data still suffer: they cost more tokens and lack local knowledge.
* Multilingual models share one space of meaning across languages.
* Vietnamese needs Unicode normalization, and one word may consist of several syllables.
* Always test in your own language; English scores guarantee nothing.
> Useful when choosing embeddings and models for a non-English product.

=== it-nhan
--- vi
? Chỉ đủ tiền gán nhãn 200 câu, nên chọn 200 câu nào?
< Bài phân loại giả định đã có sẵn nhãn. Ngoài đời, nhãn là thứ đắt nhất.
Thầy giáo chỉ có một giờ kèm bạn. Bạn sẽ hỏi bài đã biết làm, hay bài đang phân vân? **Học chủ động** để model tự chọn câu nó phân vân nhất để hỏi người.

::fig hoi-cho-dang::

Còn các cách khác khi thiếu nhãn: dùng model đã học việc khác rồi tinh chỉnh; viết vài luật thô để gán nhãn tự động rồi gộp lại; hoặc nhờ LLM gán nhãn, sau đó người kiểm tra một phần. Cách cuối nay rất phổ biến, nhưng phải đo xem LLM gán đúng tới đâu.
* Học chủ động: hỏi người ở chỗ model phân vân nhất.
* Nhãn yếu: nhiều luật thô gộp lại thành nhãn dùng được.
* LLM là một người gán nhãn mới, và cũng phải được kiểm tra.
> Rất hợp để xây bộ kiểm thử ở phần 8 với ít công sức.
--- en
? You can afford to label only 200 examples. Which 200?
< The classification lesson assumed labels exist. In practice they are the most expensive part.
A tutor has one hour for you. Do you ask about problems you can already solve, or those you are unsure of? **Active learning** lets the model choose the examples it is least sure about and ask a person.

::fig hoi-cho-dang::

There are other ways when labels are scarce: fine-tune a model that has learned something else; write a few rough rules to label automatically and combine them; or let an LLM label and have people check a portion. The last is now very common, but you must measure how accurate the LLM is.
* Active learning: ask people where the model is least sure.
* Weak labels: many rough rules combined into usable labels.
* An LLM is a new kind of annotator, and it must be checked as well.
> A good way to build the test sets of part 8 with little effort.

=== y-nghia
--- vi
? Từ mặt chữ tới điều người nói thật sự muốn có bao nhiêu tầng?
< Bài cú pháp cho cấu trúc câu, word embedding cho nghĩa của từ. Bài này đi tiếp lên trên.
Trời kéo mây đen, đồng nghiệp hỏi: "Bạn có mang ô không?" Trả lời "Có" rồi đi mất thì đúng ngữ pháp mà sai ý.

::fig tang-nghia::

Mỗi tầng cần loại hiểu biết khác nhau. Tầng dưới cần từ điển, tầng trên cần biết hoàn cảnh và ý định của người nói. LLM giỏi lên rõ rệt ở tầng trên vì đã đọc rất nhiều hội thoại, nhưng vẫn có thể trượt khi hoàn cảnh không được viết ra trong prompt.
* Các tầng: từ, cú pháp, nghĩa, ý người nói, rồi cả đoạn văn.
* Đồ thị tri thức lưu sự kiện dưới dạng "ai, quan hệ, ai".
* Ngữ dụng là phần không nói ra; muốn model hiểu thì đưa hoàn cảnh vào prompt.
> Giải thích vì sao prompt thiếu bối cảnh lại hay bị hiểu sai.
--- en
? How many levels lie between the words and what the speaker really wants?
< The syntax lesson gave sentence structure and word embeddings gave word meaning. This lesson climbs further.
Dark clouds gather and a colleague asks: "Do you have an umbrella?" Answering "Yes" and walking off is grammatical and misses the point.

::fig tang-nghia::

Each level needs a different kind of knowledge. The lower ones need a dictionary; the upper ones need the situation and the speaker's intent. LLMs have improved markedly at the top, having read many conversations, but can still slip when the situation is not written in the prompt.
* The levels: words, syntax, meaning, speaker's intent, then the whole text.
* Knowledge graphs store facts as "who, relation, whom".
* Pragmatics is what goes unsaid; to be understood, put the situation in the prompt.
> It explains why prompts without context are so often misread.

=== cay
--- vi
? Có cách phân loại nào mà người đọc hiểu được từng bước không?
< Bài phân loại dùng điểm cộng cho từng từ. Bài này dùng một chuỗi câu hỏi có hoặc không.
Bác sĩ hỏi "có sốt không?", "sốt mấy ngày?" rồi mới kết luận. Cây quyết định cũng vậy:

::fig cay-hoi::

Một cây thì dễ hiểu nhưng dễ học vẹt. Có hai cách chữa: trồng nhiều cây khác nhau rồi bỏ phiếu (**rừng ngẫu nhiên**), hoặc trồng lần lượt, cây sau chuyên sửa lỗi của các cây trước (**boosting**, như XGBoost). Với dữ liệu dạng bảng, boosting vẫn rất khó bị đánh bại.
* Cây quyết định là chuỗi câu hỏi có hoặc không, chọn câu chia nhóm rõ nhất.
* Rừng: nhiều cây độc lập bỏ phiếu. Boosting: cây sau sửa lỗi cây trước.
* Quanh LLM, cây hợp với các quyết định nhanh trên số liệu, như định tuyến.
> Gặp lại khi định tuyến câu hỏi giữa model rẻ và model đắt.
--- en
? Is there a classifier whose every step a person can follow?
< The classification lesson added up a score per word. This one uses a chain of yes-or-no questions.
A doctor asks "any fever?" and "for how many days?" before concluding. A decision tree works the same way:

::fig cay-hoi::

A single tree is easy to read but memorizes too easily. There are two cures: grow many different trees and let them vote (**random forest**), or grow them one after another, each specializing in the errors of those before (**boosting**, as in XGBoost). On tabular data, boosting remains very hard to beat.
* A decision tree is a chain of yes-or-no questions, choosing the one that separates best.
* Forest: many independent trees vote. Boosting: each tree fixes earlier errors.
* Around an LLM, trees suit quick decisions on numbers, such as routing.
> It returns when routing questions between a cheap and an expensive model.

=== may-tim-kiem
--- vi
? Hai trang cùng chứa từ cần tìm, làm sao biết trang nào đáng tin hơn?
< BM25 chấm điểm dựa trên chữ trong trang. Bài này thêm hai nguồn tin nằm ngoài trang: liên kết và cú nhấp.
Muốn biết ai là chuyên gia trong ngành, bạn xem ai hay được người khác nhắc tới, nhất là được những chuyên gia khác nhắc tới.

::fig la-phieu::

**PageRank** tính điểm này bằng cách tưởng tượng một người lướt web bấm liên kết ngẫu nhiên mãi: trang nào người đó hay ghé thì điểm cao. Cú nhấp của người dùng cũng là phiếu bầu, nhưng thiên vị: ai cũng bấm kết quả đầu, nên phải trừ phần đó ra trước khi học.
* PageRank: phiếu từ trang quan trọng nặng hơn.
* Cú nhấp là tín hiệu quý nhưng thiên về kết quả đứng đầu.
* Học xếp hạng ghép nhiều tín hiệu thành một điểm.
> Giúp hiểu vì sao RAG nên có thêm tín hiệu như ngày cập nhật và độ tin của nguồn.
--- en
? Two pages contain the words. Which one deserves more trust?
< BM25 scores the words on the page. This lesson adds two sources outside it: links and clicks.
To learn who the experts in a field are, see who gets mentioned by others, above all by other experts.

::fig la-phieu::

**PageRank** computes this by imagining a surfer who clicks random links forever: pages visited often score high. User clicks are votes too, but biased ones: everybody clicks the first result, so that effect must be removed before learning from them.
* PageRank: votes from important pages weigh more.
* Clicks are valuable signals that lean toward the top result.
* Learning to rank combines many signals into one score.
> It shows why RAG benefits from extra signals such as update date and source reliability.

=== thong-ke-tu
--- vi
? Hai từ hay đứng cạnh nhau, là một cụm thật hay chỉ tình cờ?
< N-gram đếm từ nào theo sau từ nào. Bài này hỏi con số đếm được có đáng chú ý không.
"Của" và "tôi" đứng cạnh nhau rất nhiều, nhưng vì cả hai từ đều có ở khắp nơi. "Cà" và "phê" đứng cạnh nhau thì khác: hiếm khi thấy từ này mà thiếu từ kia.

::fig di-cung-nhau::

Mẹo chung của cả bài là đừng nhìn số đếm trần. Hãy so với **số lần kỳ vọng nếu chỉ là tình cờ**. Cũng cách đó giúp tìm từ đặc trưng của một nhóm khách hàng, đoán từ gõ sai, hay nhận ra văn phong của một tác giả.
* So số lần thấy với số lần kỳ vọng do tình cờ; chênh nhiều mới đáng chú ý.
* Sửa chính tả là cân giữa "từ này hay dùng" và "lỗi gõ này hay gặp".
* Nhiều câu hỏi về kho chữ chỉ cần đếm đúng, chưa cần LLM.
> Công cụ rẻ để nhìn dữ liệu trước khi xây bất cứ thứ gì.
--- en
? Two words often appear together. Is it a real phrase or chance?
< N-grams counted which word follows which. This lesson asks whether a count is remarkable.
"Of" and "the" stand together constantly, but only because both are everywhere. "New" and "York" are different: you rarely see the second without the first.

::fig di-cung-nhau::

The trick throughout is not to look at raw counts. Compare them with the **number expected by chance**. The same method finds the words typical of one customer group, guesses the intended spelling, or recognizes an author's style.
* Compare what is seen with what chance would give; only a large gap is remarkable.
* Spelling correction balances "this word is common" with "this typo is common".
* Many questions about a text collection need careful counting, not an LLM.
> A cheap way to look at your data before building anything.

=== tac-vu
--- vi
? Gặp một bài toán chữ mới, bắt đầu từ đâu?
< Bạn đã gặp phân loại, trích xuất và hỏi đáp. Bài này xếp mọi tác vụ vào một bảng.
Sếp bảo: "Làm sao biết khách đang phàn nàn điều gì?" Đừng vội viết prompt. Hãy hỏi **đầu ra có hình dạng gì**: một nhãn, vài đoạn được đánh dấu, một điểm số, một danh sách, hay một đoạn văn?

::fig nam-hinh::

Biết hình dạng rồi thì tên tác vụ, bộ dữ liệu có sẵn và cách chấm đều tự theo ra. LLM làm được cả năm loại, nhưng vẫn phải chấm theo đúng hình dạng. Một lời khuyên thêm: nếu chọn được, hãy đưa bài toán về dạng phân loại, vì nó dễ chấm nhất.
* Hỏi đầu ra có hình dạng gì trước khi chọn model.
* Năm hình dạng: phân loại, gắn nhãn đoạn, so cặp, xếp hạng, sinh.
* Hình dạng quyết định cách chấm, dù dùng LLM hay không.
> Dùng như bảng tra trước khi bắt đầu một dự án.
--- en
? Faced with a new text problem, where do we start?
< You have met classification, extraction and question answering. This lesson puts all tasks in one table.
Your manager says: "How do we find out what customers complain about?" Do not write a prompt yet. Ask **what shape the output has**: a label, some marked spans, a score, a list, or a passage?

::fig nam-hinh::

Once you know the shape, the task name, existing datasets and scoring method follow. An LLM can do all five, but it must still be scored by shape. One more tip: if you can choose, turn the problem into classification, since it is the easiest to score.
* Ask what shape the output has before choosing a model.
* Five shapes: classify, tag spans, compare pairs, rank, generate.
* The shape sets the scoring, with or without an LLM.
> Use it as a reference table before starting a project.

=== bieu-dat
--- vi
? Có việc gì mà Transformer về nguyên tắc không làm được trong một lượt?
< Bài khối Transformer cho biết nó gồm những gì. Bài này hỏi khối đó tính được đến đâu.
Bạn kiểm tra ngoặc trong một biểu thức dài bằng cách đếm: mở thì cộng một, đóng thì trừ một.

::fig dem-ngoac::

Đếm cần số bước tăng theo độ dài. Transformer thì có số lớp **cố định**: câu dài gấp mười vẫn chỉ được nghĩ từng ấy lớp. Vì vậy với bài đủ dài, một lượt chạy là không đủ. **Chuỗi suy nghĩ** giải quyết đúng chỗ này: mỗi chữ viết ra là thêm một lượt tính, và giấy nháp thành bộ nhớ.
* Số lớp cố định nghĩa là số bước tính trong một lượt cũng cố định.
* Viết các bước ra cho model thêm bước tính và chỗ nhớ.
* "Biểu đạt được" khác với "học được": có lời giải không có nghĩa là huấn luyện sẽ tìm ra.
> Cho lý do lý thuyết đằng sau bài RL cho suy luận.
--- en
? Is there anything a Transformer cannot do, in principle, in one pass?
< The Transformer block lesson showed what it contains. This one asks how far that block can compute.
You check brackets in a long expression by counting: add one for each opening, subtract one for each closing.

::fig dem-ngoac::

Counting needs more steps as the string grows. A Transformer has a **fixed** number of layers: ten times the text, the same amount of thinking. So for long enough problems one pass is not enough. **Chain of thought** addresses exactly this: each written token is another round of computation, and the scratch paper becomes memory.
* A fixed number of layers means a fixed number of computing steps per pass.
* Writing the steps out gives the model more steps and a place to remember.
* "Can express" is not "can learn": a solution may exist that training never finds.
> It gives the theory behind the lesson on RL for reasoning.
