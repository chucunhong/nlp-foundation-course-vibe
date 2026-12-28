=== tien-xu-ly
--- vi
? Hai đoạn chữ này có giống nhau không, và khác nhau bao nhiêu?
< Bài trước đo độ giống của hai vector. Nhưng văn bản thô chưa phải vector, nó là chuỗi ký tự, và chuỗi ký tự có những cái bẫy riêng.
Bạn gõ "mèo" trên máy Mac, đồng nghiệp gõ "mèo" trên Windows. Nhìn như nhau, mà máy so sánh ra **khác**. Lý do: chữ "è" có thể lưu là một ký tự, hoặc là chữ "e" cộng dấu huyền riêng. Vì vậy bước đầu tiên luôn là **chuẩn hóa** để mọi thứ về cùng một dạng.

Sau đó tới câu hỏi "khác bao nhiêu". Cách tự nhiên nhất là đếm số lần sửa ít nhất để biến chữ này thành chữ kia:

::fig khoang-cach-sua::

Mỗi lần chèn, xóa hoặc thay một ký tự tính là một bước. Ý đơn giản này dùng cho nhiều việc: gợi ý sửa lỗi gõ, so hai câu nhận dạng giọng nói, so hai chuỗi gen.

Khi có hàng triệu văn bản thì không thể so từng cặp. Ta tóm mỗi văn bản thành một "dấu vân tay" ngắn sao cho văn bản gần trùng có vân tay gần giống. Đó là **MinHash**, và ngày nay nó vẫn dùng để lọc trang web trùng trước khi huấn luyện LLM.
* Luôn chuẩn hóa Unicode trước khi so sánh, đếm hoặc tìm kiếm tiếng Việt.
* Khoảng cách sửa là số lần chèn, xóa, thay ít nhất để biến chuỗi này thành chuỗi kia.
* MinHash tóm văn bản thành vân tay ngắn để tìm bản gần trùng trong kho lớn.
> Chữ đã sạch. Nhưng model chỉ nhận số. Vậy cắt câu thành những mảnh nào để đánh số: từng chữ cái, từng từ, hay thứ gì ở giữa?
--- en
? Are these two pieces of text the same, and if not, how different are they?
< The previous lesson measured the similarity of two vectors. Raw text is not a vector yet. It is a string of characters, with traps of its own.
You type "café" on a Mac and a colleague types "café" on Windows. They look the same, yet the computer says they are **different**. The reason: "é" can be stored as one character, or as "e" plus a separate accent. So the first step is always **normalization**, bringing everything to one form.

Then comes "how different?". The natural answer is to count the fewest edits that turn one word into the other:

::fig khoang-cach-sua::

Each insertion, deletion or replacement counts as one step. This simple idea serves many purposes: suggesting spelling fixes, scoring speech recognition, comparing gene sequences.

With millions of documents we cannot compare every pair. Instead we summarize each one as a short fingerprint, made so that near-duplicates have similar fingerprints. That is **MinHash**, still used today to remove duplicate web pages before training an LLM.
* Always normalize Unicode before comparing, counting or searching text with accents.
* Edit distance is the fewest insertions, deletions and replacements between two strings.
* MinHash reduces a text to a short fingerprint for finding near-duplicates in a large collection.
> The text is clean. But a model accepts only numbers. So into which pieces should we cut a sentence: letters, words, or something in between?

=== tokenization
--- vi
? Cắt câu thành những mảnh nào trước khi đưa cho model?
< Bài trước làm sạch chữ. Bài này đổi chữ thành dãy số nguyên mà model đọc được.
Có hai cách cắt dễ nghĩ ra, và cả hai đều dở:

- **Cắt theo từ**: "không" là một mảnh. Nhưng từ điển phình ra, và gặp từ mới như "ChatGPT" thì chịu.
- **Cắt theo chữ cái**: không bao giờ gặp từ lạ. Nhưng câu dài gấp nhiều lần, model phải tự ghép từng chữ.

**BPE** đi đường giữa: bắt đầu từ chữ cái, rồi lặp lại một việc: tìm hai mảnh hay đứng cạnh nhau nhất và gộp chúng.

::fig gop-bpe::

Sau hàng chục nghìn lần gộp, từ thường gặp thành một mảnh, từ hiếm vẫn ghép được từ các mảnh nhỏ. Mỗi mảnh gọi là một **token** và có một số thứ tự. Model chỉ thấy các số đó.

Điều này giải thích vài chuyện lạ của LLM. Model đếm chữ cái kém vì nó không thấy chữ cái. Tiếng Việt thường tốn nhiều token hơn tiếng Anh vì tokenizer được học chủ yếu từ tiếng Anh, nên tiếng Việt bị cắt vụn hơn.
* Token là mảnh chữ có đánh số; model không thấy chữ cái.
* BPE gộp dần cặp hay đứng cạnh nhau: từ quen thành một mảnh, từ lạ thành nhiều mảnh.
* Số token quyết định chi phí và độ dài ngữ cảnh, và khác nhau giữa các ngôn ngữ.
> Có token rồi, ta làm được việc hữu ích đầu tiên mà chưa cần mạng nơ-ron: tìm tài liệu chỉ bằng cách đếm từ.
--- en
? Into which pieces do we cut a sentence before giving it to a model?
< The previous lesson cleaned the text. This one turns it into the whole numbers a model reads.
Two ways of cutting come to mind, and both are poor:

- **By word**: "because" is one piece. But the vocabulary explodes, and a new word such as "ChatGPT" cannot be represented.
- **By letter**: there are never unknown words. But sentences become many times longer and the model must assemble every word itself.

**BPE** takes the middle road. Start with letters, then repeat one action: find the two pieces that most often stand side by side, and merge them.

::fig gop-bpe::

After tens of thousands of merges, common words are single pieces and rare words are still built from smaller ones. Each piece is a **token** with a number. The model sees only those numbers.

This explains some odd LLM behaviour. Models count letters badly because they do not see letters. Vietnamese usually costs more tokens than English because tokenizers learn mostly from English, so Vietnamese is cut into smaller bits.
* A token is a numbered piece of text; the model does not see letters.
* BPE merges the most frequent neighbours: familiar words become one piece, unfamiliar ones several.
* Token count sets cost and context length, and it differs between languages.
> With tokens we can do the first useful job without any neural network: finding documents simply by counting words.

=== bm25
--- vi
? Gõ vài từ, làm sao tìm ra tài liệu đúng nhất trong hàng triệu tài liệu?
< Bài trước cắt văn bản thành token. Giờ ta đếm các token đó để tìm kiếm.
Từ bài này có thêm ví dụ thứ hai sẽ theo bạn tới cuối khóa: một công ty có kho tài liệu nội bộ, và nhân viên hỏi **"nghỉ phép năm"**.

Cách ngây thơ là đọc hết mọi tài liệu xem cái nào có các từ đó. Cách tốt hơn giống mục lục cuối sách: ghi sẵn mỗi từ xuất hiện ở tài liệu nào, gọi là **chỉ mục ngược**.

::fig chi-muc-nguoc::

Có nhiều tài liệu cùng chứa từ cần tìm thì xếp hạng bằng ba ý:

1. **Từ hiếm đáng giá hơn.** "Phép" nói lên nhiều hơn "năm", vì "năm" có ở khắp nơi.
2. **Lặp lại nhiều thì tốt, nhưng lợi ích giảm dần.** Có "phép" 20 lần không tốt gấp 20 lần so với có 1 lần.
3. **Tài liệu dài bị giảm điểm**, vì nó chứa nhiều từ chỉ do nó dài.

Ghép ba ý này lại là **BM25**. Nó ra đời đầu thập niên 1990, chạy cực nhanh và vẫn là đối thủ khó chịu của các hệ hiện đại. Điểm yếu: hỏi "xin nghỉ" mà tài liệu viết "vắng mặt có lương" thì nó không thấy, vì không từ nào trùng.
* Chỉ mục ngược cho biết ngay từ nào nằm ở tài liệu nào, nên không phải đọc hết kho.
* BM25: từ hiếm nặng hơn, lặp lại có lợi ích giảm dần, tài liệu dài bị trừ.
* BM25 so chữ, không so nghĩa: khác từ là trượt.
> Đếm từ còn làm được việc khác: đọc một email và quyết định nó là thư rác hay không.
--- en
? You type a few words. How do we find the best document among millions?
< The previous lesson cut text into tokens. Now we count those tokens in order to search.
From here a second example will follow you to the end of the course: a company with a collection of internal documents, and an employee asking about **"annual leave"**.

The naive way is to read every document looking for those words. A better way works like the index at the back of a book: note in advance which documents contain each word. This is an **inverted index**.

::fig chi-muc-nguoc::

When many documents contain the words, three ideas rank them:

1. **Rare words count more.** "Leave" says more than "annual" if "annual" is everywhere in company documents.
2. **Repetition helps, with diminishing returns.** Twenty mentions are not twenty times better than one.
3. **Long documents are marked down**, because they contain many words simply by being long.

Put together, these make **BM25**. It dates from the early 1990s, runs extremely fast, and is still a tough rival for modern systems. Its weakness: ask about "time off" when the document says "paid absence", and it finds nothing, since no word matches.
* An inverted index tells at once which documents hold a word, so there is no need to read them all.
* BM25: rare words weigh more, repetition has diminishing returns, long documents are penalized.
* BM25 matches words, not meaning: different wording means a miss.
> Counting words can do another job: read an email and decide whether it is spam.

=== phan-loai
--- vi
? Làm sao dạy máy xếp một văn bản vào đúng ngăn?
< Bài trước đếm từ để tìm tài liệu. Bài này đếm từ để gán nhãn: thư rác hay không, khen hay chê.
Bạn có 1.000 email đã được đánh dấu "rác" hoặc "bình thường". Một email mới có chữ "miễn phí" và "trúng thưởng". Ba cách nghĩ sau cho ba thuật toán kinh điển:

- **Naive Bayes** hỏi ngược: nếu đây là thư rác, khả năng thấy chữ "miễn phí" là bao nhiêu? Nó đếm từ trong từng nhóm rồi so. Học chỉ bằng đếm nên rất nhanh.
- **Logistic regression** cho mỗi từ một số điểm: "trúng thưởng" +2, "họp" −1,5. Cộng điểm lại, dương thì là rác. Điểm được học bằng gradient như ở phần 0.
- **SVM** cũng kẻ một đường chia, nhưng chọn đường có **khoảng trống rộng nhất** ở hai bên, để email hơi khác một chút vẫn rơi đúng phía.

::fig duong-ranh::

Ba cách này đều coi văn bản là túi từ, không biết thứ tự: "không hay, dở" và "không dở, hay" trông như nhau. **TextCNN** bắt đầu sửa điều đó bằng cách nhìn từng cụm vài từ liền nhau.

Các model này nhỏ và rẻ. Trước khi dùng LLM cho một việc phân loại, hãy thử logistic regression trước. Nếu nó đã đủ tốt, bạn tiết kiệm được rất nhiều.
* Naive Bayes đếm; logistic regression học điểm cho từng từ; SVM tìm đường ranh rộng nhất.
* Túi từ mất thứ tự, nên khó hiểu phủ định và mỉa mai.
* Luôn thử một model nhỏ làm mốc trước khi trả tiền cho LLM.
> Tất cả cách trên bỏ qua thứ tự từ. Muốn viết tiếp một câu thì không thể bỏ qua thứ tự. Bài sau giữ lại nó theo cách đơn giản nhất: nhìn vài từ ngay phía trước.
--- en
? How do we teach a machine to put a text in the right pile?
< The previous lesson counted words to find documents. This one counts words to assign labels: spam or not, praise or complaint.
You have 1,000 emails already marked "spam" or "normal". A new one contains "free" and "winner". Three ways of thinking give three classic algorithms:

- **Naive Bayes** turns the question around: if this were spam, how likely would the word "free" be? It counts words in each group and compares. Learning is just counting, so it is very fast.
- **Logistic regression** gives every word a score: "winner" +2, "meeting" −1.5. Add them up; positive means spam. The scores are learned with gradients, as in part 0.
- **SVM** also draws a dividing line, but picks the one with the **widest gap** on both sides, so that slightly unusual emails still land on the right side.

::fig duong-ranh::

All three treat a text as a bag of words with no order: "not good, bad" and "not bad, good" look the same. **TextCNN** starts to fix this by looking at short runs of neighbouring words.

These models are small and cheap. Before using an LLM for a classification task, try logistic regression. If it is good enough, you save a great deal.
* Naive Bayes counts; logistic regression learns a score per word; SVM finds the widest margin.
* A bag of words loses order, so negation and irony are hard.
* Always try a small model as a baseline before paying for an LLM.
> All of these ignore word order. To continue a sentence we cannot. The next lesson keeps order in the simplest way: look at the few words just before.

=== ngram
--- vi
? Chỉ bằng cách đếm, máy có viết tiếp được một câu không?
< Bài trước coi câu là túi từ. Muốn đoán từ kế tiếp thì phải biết từ nào vừa đứng trước.
Trở lại với câu "Con mèo không ăn vì nó ___". Cách đơn giản nhất: mở thật nhiều sách, tìm mọi chỗ có chữ "vì nó", rồi đếm xem từ nào hay theo sau. Đó là **mô hình n-gram**.

::fig cua-so-ngram::

Nhìn 2 từ phía trước gọi là trigram (tính cả từ đang đoán là 3). Cách này chạy được thật, và từng dùng trong nhận dạng giọng nói, dịch máy, gõ tắt suốt nhiều năm. Nhưng hình trên cho thấy ngay hai vấn đề:

1. **Ngữ cảnh ngắn.** "Con mèo" và "không ăn" nằm ngoài khung nhìn, mà đó mới là manh mối quan trọng để đoán "no".
2. **Dữ liệu thưa.** Muốn nhìn xa hơn thì phải đếm cụm dài hơn, nhưng cụm dài hầu như chưa từng xuất hiện. Chưa thấy nghĩa là đếm được 0, và xác suất 0 làm hỏng cả câu.

**Làm mượt** chữa tạm vấn đề thứ hai: bớt một chút xác suất của cụm đã thấy để chia cho cụm chưa thấy, hoặc lùi về cụm ngắn hơn khi thiếu dữ liệu.
* N-gram đoán từ kế tiếp bằng cách đếm cụm vài từ liền nhau.
* Hai giới hạn: ngữ cảnh ngắn và dữ liệu thưa. Mọi kiến trúc sau đều nhằm vào hai điểm này.
* Làm mượt để không cụm nào có xác suất bằng 0.
> Bảng đếm coi "mèo" và "chó" là hai thứ không liên quan, nên học được về mèo cũng không giúp gì cho chó. Phải có cách để máy biết hai từ gần nghĩa nhau.
--- en
? Can a machine continue a sentence by counting alone?
< The previous lesson treated a sentence as a bag of words. To predict the next word, we must know which words came just before.
Back to "The cat did not eat because it ___". The simplest approach: open a huge number of books, find every place with "because it", and count what follows. That is an **n-gram model**.

::fig cua-so-ngram::

Looking at 2 previous words is called a trigram (3 including the word being predicted). It really works, and for years it powered speech recognition, machine translation and keyboards. But the picture shows two problems at once:

1. **Short context.** "The cat" and "did not eat" lie outside the window, yet they are the best clues for "was full".
2. **Sparse data.** To look further back we must count longer phrases, but long phrases have almost never occurred. Never seen means a count of 0, and a probability of 0 ruins the whole sentence.

**Smoothing** patches the second problem: take a little probability from phrases we have seen and share it with those we have not, or fall back to a shorter phrase when data is missing.
* An n-gram model predicts the next word by counting short runs of words.
* Two limits: short context and sparse data. Every later architecture targets these two.
* Smoothing ensures that no phrase has probability zero.
> A count table sees "cat" and "dog" as unrelated, so what it learns about cats is no help with dogs. We need a way for the machine to know that two words are close in meaning.

=== word-embedding
--- vi
? Làm sao để máy biết "mèo" gần nghĩa với "chó" hơn là với "ô tô"?
< Bảng đếm n-gram coi mỗi từ là một ô riêng, không liên quan nhau. Bài này đặt các từ lên một bản đồ chung.
Bạn không biết "tê tê" là gì, nhưng đọc "con tê tê cuộn tròn khi gặp nguy hiểm, ăn kiến và mối" thì đoán được nó là một con vật. Bạn hiểu từ mới **nhờ các từ xung quanh**. Máy cũng học theo cách đó.

::fig ban-do-tu::

**word2vec** biến ý này thành một trò chơi đoán: cho từ ở giữa, đoán các từ hai bên. Ban đầu mỗi từ có một vector ngẫu nhiên. Mỗi lần đoán sai thì chỉnh vector một chút. "Mèo" và "chó" hay đứng cạnh những từ giống nhau (ăn, ngủ, nuôi, lông), nên sau hàng triệu lần chỉnh, hai vector bị kéo lại gần nhau. Không ai dạy máy rằng chúng là thú cưng.

Cách này sửa được điểm yếu của n-gram: điều học được về "mèo" giờ lan sang "chó", vì hai vector gần nhau.

Còn một giới hạn. Mỗi từ chỉ có **một** vector cố định. "Đường" trong "đường phố" và "đường" trong "cà phê đường" bị dồn vào cùng một điểm, dù nghĩa khác hẳn.
* Từ có ngữ cảnh giống nhau thì có vector gần nhau.
* word2vec học bằng trò đoán từ xung quanh, không cần ai gán nhãn.
* Mỗi từ chỉ có một vector cố định nên không phân biệt được từ nhiều nghĩa.
> Mỗi từ đã có vector, nhưng một câu là nhiều từ có thứ tự. Cần một thứ đọc lần lượt từng từ và nhớ được những gì đã đọc.
--- en
? How can a machine know that "cat" is closer in meaning to "dog" than to "car"?
< An n-gram table gives every word its own cell, with no link between them. This lesson places words on a shared map.
You may not know the word "pangolin", but after reading "the pangolin curls up when threatened and eats ants and termites" you can guess it is an animal. You understand a new word **from the words around it**. Machines learn the same way.

::fig ban-do-tu::

**word2vec** turns this into a guessing game: given the middle word, guess its neighbours. At first every word has a random vector. Each wrong guess nudges the vectors. "Cat" and "dog" tend to appear near the same words (eat, sleep, keep, fur), so after millions of nudges their vectors are pulled together. Nobody told the machine that both are pets.

This repairs the n-gram weakness: what is learned about "cat" now carries over to "dog", because the two vectors are close.

One limit remains. Each word has a **single** fixed vector. "Bank" in "river bank" and "bank" in "bank account" share one point, although the meanings differ.
* Words that appear in similar contexts get similar vectors.
* word2vec learns by guessing neighbouring words, with no human labels.
* One fixed vector per word cannot separate a word's different meanings.
> Every word now has a vector, but a sentence is many words in order. We need something that reads them one at a time and remembers what it has read.
