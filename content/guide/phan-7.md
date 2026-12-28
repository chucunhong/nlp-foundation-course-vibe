=== dense-retrieval
--- vi
? Làm sao tìm được "phép năm" khi người ta hỏi "xin nghỉ có lương"?
< Ở phần 1, BM25 tìm rất nhanh nhưng chỉ khi từ trùng nhau. Sau đó bạn học word embedding: nghĩa gần thì vector gần. Bài này ghép hai ý đó.
Nhân viên hỏi "xin nghỉ có lương thế nào?", còn tài liệu có tiêu đề "Quy định phép năm". Không từ nào trùng, BM25 bỏ qua. Người đọc thì hiểu ngay đó là cùng một chuyện.

::fig tim-nghia::

**Tìm theo nghĩa** đổi cả câu hỏi lẫn mọi đoạn tài liệu thành vector, rồi lấy các đoạn gần nhất. Model tạo vector thường thuộc họ BERT, được dạy bằng cách kéo câu hỏi lại gần đoạn trả lời đúng và đẩy ra xa đoạn sai.

Có ba mức, đánh đổi giữa nhanh và kỹ:

1. **Bi-encoder**: đổi câu hỏi và tài liệu thành vector riêng, so một lần. Vector tài liệu tính sẵn được nên rất nhanh. Dùng để lọc từ hàng triệu xuống khoảng 100.
2. **ColBERT**: giữ một vector cho mỗi từ rồi so từng từ. Kỹ hơn, tốn chỗ hơn.
3. **Cross-encoder**: đọc câu hỏi và tài liệu cùng nhau, từng từ nhìn thẳng tới nhau. Kỹ nhất, nhưng chậm. Dùng để **xếp lại** 100 kết quả còn 5.

Tìm theo nghĩa không thay hẳn BM25. Với mã biểu mẫu như "CTP-07" hay tên riêng, trùng chữ vẫn chắc hơn. Vì vậy hệ thật thường dùng cả hai.
* Bi-encoder so nghĩa bằng khoảng cách vector, nhanh vì vector tài liệu tính sẵn được.
* Quy trình phổ biến: lọc nhanh lấy khoảng 100, rồi cross-encoder xếp lại còn vài đoạn.
* BM25 giỏi mã số và tên riêng, dense giỏi diễn đạt khác; nên dùng cả hai.
> Câu hỏi còn lại: có 100 triệu vector thì tìm vector gần nhất thế nào cho kịp?
--- en
? How do we find "annual leave" when someone asks about "paid time off"?
< In part 1, BM25 searched very fast but only when words matched. Then you learned word embeddings: close meaning, close vectors. This lesson joins the two ideas.
An employee asks "how do I get paid time off?", and the document is titled "Annual leave policy". No word matches, so BM25 passes over it. A person sees at once that they are the same thing.

::fig tim-nghia::

**Search by meaning** turns the question and every chunk of the documents into vectors and takes the nearest ones. The model that makes the vectors is usually from the BERT family, taught by pulling a question toward its correct passage and pushing it away from wrong ones.

There are three levels, trading speed for care:

1. **Bi-encoder**: turn question and document into vectors separately and compare once. Document vectors can be computed in advance, so it is very fast. Use it to go from millions down to about 100.
2. **ColBERT**: keep one vector per word and compare word by word. More careful, more storage.
3. **Cross-encoder**: read question and document together, every word looking at every other. Most careful, but slow. Use it to **rerank** 100 results down to 5.

Search by meaning does not replace BM25. For form codes such as "CTP-07" or proper names, matching letters is still safer. So real systems usually run both.
* A bi-encoder compares meaning by vector distance, fast because document vectors are precomputed.
* A common pipeline: quickly fetch about 100, then let a cross-encoder rerank them to a few.
* BM25 is good at codes and names, dense search at different wording; use both.
> One question remains: with 100 million vectors, how do we find the nearest in time?

=== ann
--- vi
? Có 100 triệu vector, làm sao tìm cái gần nhất trong vài mili giây?
< Bài trước đổi mọi thứ thành vector rồi "lấy cái gần nhất". Ba chữ đó giấu một lượng tính toán khổng lồ.
Bạn tìm một quán phở gần nhà. Bạn không đo khoảng cách tới mọi quán trên cả nước. Bạn chỉ nhìn trong phường mình, có thể thêm phường bên cạnh. Có thể bỏ sót một quán nằm ngay bên kia ranh giới, nhưng đổi lại nhanh hơn hàng nghìn lần. Đó là tìm gần đúng, **ANN**.

::fig chia-o::

- **IVF** chia bản đồ thành ô, như phường. Khi hỏi thì chỉ xem vài ô gần nhất. Xem nhiều ô hơn thì ít sót hơn và chậm hơn.
- **HNSW** nối mỗi điểm với vài hàng xóm. Khi hỏi thì đi từ hàng xóm này sang hàng xóm khác, luôn về phía gần đích hơn. Có thêm các tầng trên với những bước nhảy dài, giống đi đường cao tốc trước rồi mới vào ngõ.
- **PQ** không giảm số điểm phải xem, mà **nén mỗi vector** thành một mã ngắn, để cả kho vừa trong bộ nhớ.

Điều cần nhớ khi dùng: các phương pháp này đều **có thể bỏ sót**. Bạn chỉnh một con số để chọn giữa nhanh và đủ, và nên đo xem mình đang sót bao nhiêu so với cách tìm vét cạn.
* ANN chấp nhận bỏ sót vài kết quả để nhanh hơn rất nhiều lần.
* IVF chia ô, HNSW đi theo đồ thị hàng xóm, PQ nén vector.
* Luôn đo recall so với tìm vét cạn để biết mình đang đánh đổi bao nhiêu.
> Đã tìm được đoạn đúng, nhanh. Nhưng người hỏi muốn câu trả lời, không phải một danh sách đoạn văn.
--- en
? With 100 million vectors, how do we find the nearest in a few milliseconds?
< The previous lesson turned everything into vectors and "took the nearest". Those words hide a huge amount of computing.
You want a café near home. You do not measure the distance to every café in the country. You look in your own district, perhaps the next one too. You might miss one just across the boundary, but the search is thousands of times faster. That is approximate search, **ANN**.

::fig chia-o::

- **IVF** divides the map into cells, like districts. A query looks only at the few nearest cells. More cells means fewer misses and less speed.
- **HNSW** links each point to a few neighbours. A query walks from neighbour to neighbour, always closer to the target. Upper layers hold long jumps, like taking the motorway before the side streets.
- **PQ** does not reduce how many points are examined. It **compresses each vector** into a short code so that the whole collection fits in memory.

What to remember in use: all these methods **can miss results**. One setting trades speed against completeness, and you should measure how much you miss compared with an exhaustive search.
* ANN accepts a few misses in return for a very large speed-up.
* IVF splits into cells, HNSW walks a graph of neighbours, PQ compresses vectors.
* Always measure recall against exhaustive search to know what you are trading.
> We can find the right passage quickly. But people want an answer, not a list of passages.

=== rag
--- vi
? Làm sao để LLM trả lời đúng về tài liệu mà nó chưa từng đọc?
< Bạn có hai nửa: LLM biết viết nhưng không biết chuyện công ty, và bộ tìm kiếm biết chỗ nhưng không biết viết. RAG nối chúng lại.
Hỏi LLM "Tôi được nghỉ phép mấy ngày?" thì nó sẽ đoán một con số nghe hợp lý. Nó không nói dối, nó chỉ làm điều được dạy: viết tiếp cho trôi chảy.

Hãy đổi bài thi từ **học thuộc** sang **mở sách**. Tìm trang có câu trả lời, đặt trước mặt model, rồi bảo: "Chỉ dựa vào trang này, trả lời và ghi rõ lấy từ đâu."

::fig sach-mo::

Ba lựa chọn quan trọng nhất:

1. **Cắt đoạn**: quá dài thì loãng, quá ngắn thì mất bối cảnh. "Được cộng thêm 1 ngày" vô nghĩa nếu không biết đang nói về phép năm. Nên gắn tiêu đề vào từng đoạn.
2. **Tìm lai**: chạy cả BM25 và tìm theo nghĩa, rồi gộp theo thứ hạng (**RRF**).
3. **Cho phép nói không biết**: không có dòng này trong prompt thì model sẽ bịa khi tìm trượt.

Khi RAG trả lời sai, hãy xem các đoạn được tìm ra **trước khi** đổ lỗi cho model. Thường thì trang đúng chưa từng tới tay nó.

(Đoạn code trong bài dùng bản nội quy cũ, 12 ngày phép. Sang phần 9, công ty sửa thành 14 ngày, và bạn sẽ thấy chuyện gì xảy ra nếu bản cũ còn sót lại.)
* RAG là thi mở sách: tìm đoạn liên quan, đưa vào prompt, trả lời kèm nguồn.
* Phần lớn lỗi nằm ở trích chữ, cắt đoạn và tìm kiếm, không phải ở LLM.
* Luôn cho model quyền nói "không tìm thấy", và đặt mỗi đoạn kèm bối cảnh của nó.
> RAG này tìm đúng một lần rồi trả lời, dù tìm được hay không. Một người cẩn thận sẽ xem kết quả, thấy thiếu thì tìm lại.
--- en
? How can an LLM answer correctly about documents it has never read?
< You have two halves: an LLM that writes but knows nothing about the company, and a search engine that knows where things are but cannot write. RAG joins them.
Ask an LLM "How many days of leave do I get?" and it guesses a plausible number. It is not lying. It does what it was taught: continue smoothly.

Change the exam from **closed book** to **open book**. Find the page with the answer, put it in front of the model, and say: "Using only this page, answer and state your source."

::fig sach-mo::

The three choices that matter most:

1. **Chunking**: too long and the answer is diluted, too short and context is lost. "One more day is added" means nothing unless we know it is about annual leave. Attach the title to each chunk.
2. **Hybrid search**: run both BM25 and search by meaning, then merge by rank (**RRF**).
3. **Permission to say "I don't know"**: without that line in the prompt, the model invents when the search misses.

When RAG answers wrongly, look at the retrieved chunks **before** blaming the model. Often the right page never reached it.

(The code in this lesson uses the old handbook, with 12 days of leave. In part 9 the company changes it to 14, and you will see what happens if the old version is left behind.)
* RAG is an open-book exam: find relevant chunks, put them in the prompt, answer with sources.
* Most failures lie in text extraction, chunking and search, not in the LLM.
* Always let the model say "not found", and give each chunk its context.
> This RAG searches exactly once and then answers, whatever it found. A careful person would check the results and search again if something is missing.

=== rag-nang-cao
--- vi
? Khi một lần tìm không đủ thì làm gì?
< RAG cơ bản tìm một lần rồi trả lời. Bài này thêm bước nhìn lại kết quả.
Câu hỏi: "Trưởng phòng của tôi còn bao nhiêu ngày phép?" Không đoạn nào chứa sẵn câu trả lời. Trước hết phải tìm xem ai là trưởng phòng, rồi mới tìm số ngày phép của người đó. Một lần tìm chắc chắn trượt.

::fig rag-lap::

Hãy phân loại câu hỏi khó để chọn đúng cách:

- **Nhiều bước**: cần kết quả của lần tìm trước để biết phải tìm gì tiếp. Dùng **agentic RAG**: cho model tự gọi công cụ tìm nhiều lần.
- **Kết quả kém hoặc thiếu**: thêm bước tự kiểm tra. **CRAG** chấm các đoạn tìm được, kém thì tìm nguồn khác. **Self-RAG** dạy model tự hỏi có cần tìm không và đoạn này có giúp không.
- **Hỏi về toàn bộ kho**: "Nhân viên hay phàn nàn điều gì nhất?" Không đoạn riêng lẻ nào trả lời được. **GraphRAG** dựng trước một bản đồ các khái niệm và viết tóm tắt cho từng cụm.
- **Không có đáp án**: câu trả lời đúng là "tôi không tìm thấy".

Đừng dùng hết mọi thứ cùng lúc. Mỗi bước thêm vào là thêm chậm và thêm tiền. Hãy bắt đầu với RAG cơ bản, xem câu nào sai, rồi thêm đúng thứ chữa được loại sai đó.
* Câu hỏi nhiều bước cần tìm nhiều lần, lần sau dựa vào kết quả lần trước.
* Thêm bước hỏi "đủ bằng chứng chưa?" trước khi trả lời, và cho phép dừng với "không tìm thấy".
* Chỉ thêm độ phức tạp khi đã thấy loại lỗi mà nó chữa được.
> Dù RAG kiểu nào, cuối cùng mọi thứ vẫn đi vào một prompt. Viết prompt đó thế nào cho tốt?
--- en
? What do we do when one search is not enough?
< Basic RAG searches once and answers. This lesson adds a step that looks at the results.
A question: "How many days of leave does my manager have left?" No chunk holds the answer. First we must find who the manager is, then look up that person's leave. A single search is bound to miss.

::fig rag-lap::

Sort hard questions by type to pick the right remedy:

- **Several steps**: the result of one search tells you what to search for next. Use **agentic RAG**: let the model call the search tool repeatedly.
- **Poor or missing results**: add a self-check. **CRAG** grades the retrieved chunks and turns to another source if they are weak. **Self-RAG** teaches the model to ask whether a search is needed and whether a chunk helps.
- **About the whole collection**: "What do employees complain about most?" No single chunk can answer. **GraphRAG** builds a map of concepts in advance and writes a summary for each cluster.
- **No answer exists**: the right reply is "I could not find it".

Do not use everything at once. Each added step costs time and money. Start with basic RAG, see which questions fail, then add the one thing that cures that kind of failure.
* Multi-step questions need several searches, each building on the last.
* Add an "is there enough evidence?" step before answering, and allow "not found" as an ending.
* Add complexity only once you have seen the kind of error it cures.
> Whatever the kind of RAG, everything ends up in a prompt. How do we write that prompt well?

=== prompt
--- vi
? Cùng một model, sao có người nhận được câu trả lời tốt hơn hẳn?
< RAG đưa tài liệu vào prompt. Bài này nói về chính cái prompt đó: để gì vào, theo thứ tự nào.
Hãy tưởng tượng bạn giao việc cho một đồng nghiệp mới: rất giỏi, nhưng không biết gì về công ty bạn. "Trả lời email này giúp mình" thì họ sẽ phải đoán. Nói rõ cho ai, giọng thế nào, dựa vào tài liệu nào, kèm một ví dụ tốt, thì họ làm được ngay. Prompt cũng vậy.

::fig khung-prompt::

Bốn điều có tác dụng rõ nhất:

1. **Nói rõ và nói lý do.** "Viết ngắn, vì người đọc xem trên điện thoại" tốt hơn "viết ngắn".
2. **Cho ví dụ.** Hai, ba ví dụ thường dạy được định dạng tốt hơn cả đoạn mô tả. Model bắt chước mẫu mà không đổi trọng số nào.
3. **Cho chỗ để nghĩ.** Với bài nhiều bước, viết các bước ra giúp model không phải nhảy thẳng tới đáp số. Các model suy luận ở phần 5 tự làm việc này.
4. **Đưa đúng thông tin, đừng đưa thừa.** Ngữ cảnh dài không miễn phí: tốn tiền, và chi tiết quan trọng dễ bị bỏ sót giữa đống chữ.

Khi prompt đã vào sản phẩm, hãy coi nó như code: lưu phiên bản, có bộ kiểm thử, và mỗi lần chỉ đổi một thứ.
* Prompt tốt là bản giao việc rõ: việc gì, quy tắc nào, ví dụ, tài liệu, dạng đầu ra.
* Phần cố định đặt trước để dùng lại cache; phần thay đổi đặt cuối.
* Coi prompt như code: có phiên bản và có bộ kiểm thử.
> Tới giờ model chỉ nói. Nếu người dùng bảo "đăng ký cho tôi nghỉ thứ Sáu" thì nó phải làm được một việc thật.
--- en
? Why do some people get much better answers from the same model?
< RAG puts documents into a prompt. This lesson is about the prompt itself: what goes in, and in what order.
Imagine handing a task to a new colleague who is very capable but knows nothing about your company. "Answer this email for me" leaves them guessing. Say who it is for, what tone to use, which document to rely on, add one good example, and they can start at once. A prompt is the same.

::fig khung-prompt::

Four things help most clearly:

1. **Be explicit and give reasons.** "Keep it short, because people read this on a phone" beats "keep it short".
2. **Give examples.** Two or three often teach a format better than a paragraph of description. The model imitates them without any weight changing.
3. **Leave room to think.** For multi-step problems, writing the steps out spares the model from jumping to the answer. The reasoning models of part 5 do this on their own.
4. **Give the right information, not extra.** Long context is not free: it costs money, and key details get lost among the rest.

Once a prompt is part of a product, treat it like code: keep versions, have a test set, and change one thing at a time.
* A good prompt is a clear brief: task, rules, examples, documents, form of output.
* Put fixed parts first so the cache can be reused; put changing parts last.
* Treat prompts as code, with versions and tests.
> So far the model only talks. If a user says "book me off on Friday", it has to do something real.

=== agent
--- vi
? Làm sao để LLM không chỉ trả lời mà còn làm được việc?
< Prompt giúp model nói đúng. Agent cho nó thêm công cụ và quyền thử nhiều bước.
"Đăng ký cho tôi nghỉ thứ Sáu." Muốn làm việc này, cần xem bạn còn ngày phép không, thứ Sáu có trùng lịch họp không, rồi gửi đơn. Mỗi bước phụ thuộc kết quả bước trước. LLM không tự bấm nút được, nhưng nó **viết ra được yêu cầu**: "hãy gọi công cụ xem_ngày_phép".

::fig vong-agent::

Agent chỉ là một vòng lặp:

1. Model đọc mọi thứ đã xảy ra và chọn: gọi công cụ, hay trả lời luôn.
2. **Chương trình của bạn** kiểm tra yêu cầu, rồi chạy công cụ.
3. Kết quả được thêm vào ngữ cảnh. Quay lại bước 1.

Điểm quan trọng nhất trong hình: model không bao giờ tự chạy gì. Vì vậy mọi quyền hạn và mọi chốt an toàn nằm ở **chương trình của bạn**. Việc xem thì cho chạy luôn, việc có hậu quả như gửi đơn thì hỏi người trước.

Một bí quyết đơn giản mà hiệu quả: thông báo lỗi phải giúp model sửa được. "Không tìm thấy, các lựa chọn hợp lệ là…" tốt hơn nhiều so với "Lỗi 500".
* Agent là vòng lặp: model chọn hành động, chương trình chạy, kết quả quay lại ngữ cảnh.
* Model chỉ viết yêu cầu; quyền và chốt an toàn nằm ở chương trình.
* Luôn giới hạn số bước, và hỏi người trước những việc khó hoàn tác.
> Bạn đã xây được trợ lý. Nó có tốt không? "Thấy cũng ổn" không phải là câu trả lời. Phần 8 dạy cách đo.
--- en
? How can an LLM do things as well as answer?
< Prompts help a model say the right thing. An agent also gives it tools and the freedom to take several steps.
"Book me off on Friday." To do that, something must check whether you have leave left, whether Friday clashes with a meeting, and then submit the request. Each step depends on the last. An LLM cannot press buttons, but it can **write a request**: "please call the check_leave tool".

::fig vong-agent::

An agent is just a loop:

1. The model reads everything so far and chooses: call a tool, or answer now.
2. **Your program** checks the request and runs the tool.
3. The result is added to the context. Back to step 1.

The most important point in the picture: the model never runs anything itself. So all permissions and all safety checks live in **your program**. Looking things up can run directly; actions with consequences, such as submitting a request, should ask a person first.

One simple and effective trick: error messages should help the model recover. "Not found; valid options are…" is far better than "Error 500".
* An agent is a loop: the model picks an action, the program runs it, the result returns to the context.
* The model only writes requests; permissions and safety checks live in the program.
* Always cap the number of steps, and ask a person before anything hard to undo.
> You have built an assistant. Is it any good? "Looks fine to me" is not an answer. Part 8 teaches how to measure.
