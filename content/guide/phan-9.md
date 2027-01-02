=== ung-dung
--- vi
? Người ta đang dựng gì với LLM, và mỗi loại hay hỏng ở đâu?
< Bạn đã có đủ linh kiện và thước đo. Trước khi chọn model, hãy xem những sản phẩm chúng ghép thành.
Một xưởng mộc có cùng bộ đồ nghề, nhưng đóng ghế khác đóng thuyền. Ghế hỏng thì gãy chân, thuyền hỏng thì rò nước, nên cách **thử** cũng khác nhau. Ứng dụng LLM y như vậy.

::fig ba-hinh-dang::

Lấy ba ví dụ:

1. **Phân loại email**: gọi model một lần là xong. Chấm bằng cách so với nhãn đúng.
2. **Đọc hóa đơn**: vài bước cố định do code sắp xếp. Mỗi ô đúng 98% nghe rất cao, nhưng tờ có 12 ô thì cứ khoảng 5 tờ lại có 1 tờ sai. Vì vậy cần luật kiểm tra và người xem lại tờ đáng ngờ.
3. **Hỗ trợ khách**: model tự quyết bước kế tiếp. Phải chấm xem việc có xong thật không, chứ không phải khách có thôi hỏi không.

Càng cho model tự quyết nhiều thì càng làm được việc lạ, và càng khó chấm. Hãy bắt đầu từ hình dạng đơn giản nhất.
* Ba hình dạng: một lần gọi, quy trình cố định, agent. Chọn cái đơn giản nhất còn đủ dùng.
* Mỗi ứng dụng có kiểu hỏng riêng; biết kiểu hỏng thì mới biết phải đo gì.
* Đo cả ba tầng: từng khâu, cả việc, và lợi ích kinh doanh.
> Dù dựng loại nào, bước đầu tiên cũng là một câu hỏi tốn tiền: dùng model nào?
--- en
? What are people building with LLMs, and where does each kind tend to fail?
< You have all the parts and the measuring tools. Before choosing a model, look at the products they make up.
A carpenter uses the same tools for a chair and a boat. A bad chair breaks a leg, a bad boat leaks, so they are **tested** differently. LLM applications are the same.

::fig ba-hinh-dang::

Three examples:

1. **Sorting email**: one model call and done. Grade it against the correct labels.
2. **Reading invoices**: a few fixed steps arranged by code. 98% per field sounds high, but with 12 fields about 1 page in 5 contains an error. So we need checking rules, and a person for the suspicious pages.
3. **Customer support**: the model decides the next step. We must grade whether the job was really done, not whether the customer stopped asking.

The more the model decides, the more unusual the jobs it can handle, and the harder it is to grade. Start from the simplest shape.
* Three shapes: one call, fixed workflow, agent. Choose the simplest that is enough.
* Each application fails in its own way; know the failure and you know what to measure.
* Measure three levels: each stage, the whole job, and the business benefit.
> Whatever you build, the first step is a costly question: which model?

=== chon-model
--- vi
? Giữa hàng trăm model, chọn cái nào cho việc của mình?
< Bài benchmark khuyên dùng bộ kiểm thử của riêng mình để quyết định. Đây là lúc dùng nó.
Thuê người cho một việc, bạn không thuê người giỏi nhất thế giới. Bạn cần người **làm được việc này**, với mức lương hợp lý. Chọn model cũng vậy, và nên đi **từ trên xuống**:

::fig ha-dan::

1. **Viết 50–200 ví dụ thật** kèm cách chấm, ví dụ các câu hỏi nhân viên hay hỏi. Chưa có bước này thì mọi so sánh chỉ là cảm giác.
2. **Thử model mạnh nhất trước.** Nếu nó cũng không làm được thì lỗi ở đề bài hoặc dữ liệu, đừng mất công thử model nhỏ.
3. **Hạ dần** cho tới khi điểm rơi xuống dưới mức chấp nhận được. Dừng ở model rẻ nhất còn đạt.

Khi tính tiền, hãy tính theo **một việc hoàn thành**. Model rẻ gấp 10 mà sai nhiều, mỗi lần sai lại cần người sửa, thì cuối cùng có thể đắt hơn.

Dùng API hay tự chạy? Mặc định là API. Tự chạy khi dữ liệu không được phép ra ngoài, khi lượng dùng rất lớn và đều, hoặc khi cần model đã tinh chỉnh riêng. Nhiều người quên tính công người vận hành.
* Có bộ ví dụ thật trước, chọn model sau.
* Bắt đầu từ model mạnh nhất rồi hạ dần tới cái rẻ nhất còn đủ tốt.
* Tính tiền theo việc hoàn thành, gồm cả công sửa lỗi.
> Đã chọn được model. Một người dùng thì chạy ngon. Vậy 500 người cùng bấm gửi lúc 9 giờ sáng thì sao?
--- en
? Among hundreds of models, which one suits your task?
< The benchmark lesson advised deciding with your own test set. This is where you use it.
When you hire for a job, you do not hire the best person in the world. You need someone who **can do this job** at a fair price. Choosing a model is the same, and it works best **from the top down**:

::fig ha-dan::

1. **Write 50–200 real examples** with a way to mark them, such as the questions employees really ask. Without this, every comparison is a feeling.
2. **Try the strongest model first.** If it fails too, the problem is the task or the data, so do not waste time on small models.
3. **Step down** until the score drops below what you can accept. Stop at the cheapest one that still passes.

Count cost **per finished task**. A model ten times cheaper that errs often, with a person fixing each error, may end up costing more.

API or run it yourself? Default to an API. Run your own when data may not leave, when volume is very large and steady, or when you need a specially fine-tuned model. Many people forget to count the staff who keep it running.
* Real examples first, model choice second.
* Start with the strongest model and step down to the cheapest that is good enough.
* Count cost per finished task, including the work of fixing errors.
> The model is chosen and runs well for one user. What happens when 500 people press send at 9 in the morning?

=== phuc-vu
--- vi
? Làm sao phục vụ hàng trăm người cùng lúc mà ai cũng thấy nhanh?
< Phần 6 làm cho một câu trả lời nhanh lên. Bài này làm cho cả đám đông đều thấy nhanh.
Một quán cà phê pha một ly mất 1 phút. Nếu mỗi phút có đúng một khách thì không ai phải chờ. Nhưng khách không đến đều: có lúc 5 người cùng vào, có lúc vắng. Quán càng kín việc thì mỗi lần dồn khách càng lâu mới gỡ được.

::fig hang-cho::

Đây là điều bất ngờ nhất khi vận hành: chạy máy ở 95% công suất **không phải là tiết kiệm**. Hàng chờ bùng nổ rất lâu trước khi đầy. Hãy để dư chỗ, và khi quá tải thì từ chối sớm, còn hơn bắt mọi người cùng chờ vô tận.

Hai con số người dùng cảm nhận được:

- **TTFT**: bao lâu thì chữ đầu tiên hiện ra. Đây là pha đọc đề ở phần 6, cộng thời gian xếp hàng.
- **TPOT**: chữ chạy nhanh hay chậm. Đây là pha viết.

Hãy nhìn **p95**, tức mức mà 95% người dùng được phục vụ nhanh hơn, đừng nhìn trung bình. Trung bình 1 giây có thể che mất việc cứ 20 người lại có một người chờ 15 giây.

Các phần mềm như vLLM đã làm sẵn những gì bạn học ở phần 6: gộp lô liên tục, quản lý KV cache, dùng lại phần đầu chung.
* Gần đầy tải thì thời gian chờ vọt lên; luôn để dư công suất.
* Theo dõi TTFT và TPOT ở p95, không phải trung bình.
* Quá tải thì từ chối sớm thay vì để hàng chờ dài vô tận.
> Máy chủ đã vững. Giờ dựng hệ đầu tiên lên trên: trợ lý trả lời nội quy, lần này là bản thật chứ không phải demo.
--- en
? How do we serve hundreds of people at once and keep it fast for all?
< Part 6 made one answer fast. This lesson makes it fast for a crowd.
A café takes one minute per coffee. If exactly one customer came each minute, nobody would wait. But customers do not arrive evenly: sometimes five at once, sometimes none. The busier the café, the longer each rush takes to clear.

::fig hang-cho::

This is the biggest surprise in operations: running machines at 95% of capacity **is not thrift**. The queue explodes long before the server is full. Leave headroom, and when overloaded refuse early instead of making everyone wait forever.

Two numbers users can feel:

- **TTFT**: how long until the first word appears. This is the prompt-reading phase of part 6 plus time in the queue.
- **TPOT**: how fast the text flows. This is the writing phase.

Watch **p95**, the level that 95% of users beat, not the average. An average of 1 second can hide the fact that one user in 20 waits 15.

Software such as vLLM already does what you learned in part 6: continuous batching, KV cache management, reuse of shared prefixes.
* Near full load, waiting shoots up; always leave headroom.
* Track TTFT and TPOT at p95, not on average.
* When overloaded, refuse early instead of letting the queue grow without end.
> The server is solid. Now build the first system on it: the policy assistant, this time for real and not a demo.

=== rag-thuc-te
--- vi
? Từ bản demo tới hệ RAG mà cả công ty tin dùng còn thiếu gì?
< Ở phần 7 bạn có một đường ống RAG chạy được, ở phần 8 bạn biết đo nó. Bài này đưa nó vào công ty thật, nơi tài liệu thay đổi và không phải ai cũng được xem mọi thứ.
Công ty đổi nội quy: phép năm từ 12 lên 14 ngày. Hôm sau trợ lý vẫn trả lời "12 ngày", kèm cả nguồn. Bạn sửa prompt, đổi model lớn hơn, vẫn sai. Vì lỗi không nằm ở đó:

::fig tang-hong::

Đoạn văn cũ vẫn còn trong kho. Đây là loại lỗi hay gặp nhất ngoài thực tế, và là lý do phải **lần từng tầng** thay vì sửa bừa.

Bốn thứ mà demo thường thiếu:

1. **Cập nhật đúng cách**: tài liệu đổi thì thêm đoạn mới và **xóa** đoạn cũ.
2. **Quyền xem**: lọc theo người hỏi **trước khi** tìm. Đưa bảng lương cho model rồi dặn "đừng nói ra" không phải là bảo mật.
3. **Biết im lặng**: không đủ bằng chứng thì nói không tìm thấy và chỉ người để hỏi.
4. **Đo trước khi đổi**: có 50 câu hỏi kèm đáp án thì mỗi lần đổi mới biết là tốt lên hay tệ đi.

Và nếu kho chỉ có vài chục trang, hãy đưa thẳng tất cả vào prompt. Không cần RAG.
* Tài liệu đổi thì phải xóa đoạn cũ khỏi kho, không chỉ thêm đoạn mới.
* Lọc quyền ở bước tìm kiếm, không phải bằng lời dặn trong prompt.
* Trả lời sai thì lần từng tầng: nạp, quyền, tìm, viết, kiểm.
> Trợ lý đã trả lời đúng. Giờ người dùng muốn nó gửi luôn đơn nghỉ. Sai ở đây không còn là một câu chữ sai, mà là một việc đã lỡ làm.
--- en
? What is missing between a demo and a RAG system the whole company trusts?
< In part 7 you built a working RAG pipeline and in part 8 you learned to measure it. Now it enters a real company, where documents change and not everyone may see everything.
The company changes its policy: annual leave goes from 12 to 14 days. The next day the assistant still says "12 days", with a source. You edit the prompt and try a larger model; still wrong. The fault is elsewhere:

::fig tang-hong::

The old chunk is still in the collection. This kind of failure is very common in practice, and it is why we **check layer by layer** instead of changing things at random.

Four things demos usually lack:

1. **Proper updates**: when a document changes, add new chunks and **delete** the old ones.
2. **Access rights**: filter by who is asking **before** searching. Giving the model the payroll and telling it not to mention it is not security.
3. **Knowing when to stay silent**: without enough evidence, say it was not found and name someone to ask.
4. **Measuring before changing**: with 50 questions and answers, each change can be seen to help or hurt.

And if the collection is only a few dozen pages, put all of it in the prompt. You do not need RAG.
* When a document changes, delete the old chunks as well as adding new ones.
* Enforce access rights in the search step, not by a request in the prompt.
* When an answer is wrong, check layer by layer: loading, access, search, writing, checking.
> The assistant answers correctly. Now users want it to submit the leave request too. A mistake here is no longer a wrong sentence but a thing already done.

=== agent-thuc-te
--- vi
? Làm sao để agent làm việc thật hàng nghìn lần mà không gây họa?
< Phần 7 cho vòng lặp agent. Bài này xây phần quanh vòng lặp đó, vì từ đây mỗi bước đều có hậu quả.
Agent xử lý đơn nghỉ phép qua 10 bước, mỗi bước đúng 95%. Nghe rất tốt. Nhưng để cả việc đúng thì **mọi bước** đều phải đúng, và 0,95 nhân 10 lần chỉ còn khoảng 60%.

::fig cong-don-loi::

Có ba cách chữa, theo thứ tự nên thử:

1. **Bớt bước.** Phần nào luôn làm giống nhau thì viết thành code thường. Nhiều việc tưởng cần agent, thật ra chỉ cần một quy trình cố định có gọi model ở một hai chỗ.
2. **Kiểm tra sau mỗi bước.** Đơn đã gửi chưa? Đọc lại xem. Phát hiện được lỗi ngay thì làm lại được, và đường cong trong hình gần như nằm ngang.
3. **Đặt chốt trước việc khó hoàn tác.** Gửi email, xóa dữ liệu, chuyển tiền thì hỏi người.

Các luật này phải nằm trong **code**, không phải trong prompt. "Đừng gửi quá 3 đơn" viết trong prompt là lời nhờ, viết trong code là luật.

Hai việc hay bị quên: **lưu trạng thái** để máy sập giữa chừng thì chạy tiếp được, và **chống làm trùng** để làm lại một bước không gửi hai đơn.
* Sai số nhân lên qua từng bước: 95% mỗi bước, 10 bước chỉ còn khoảng 60%.
* Bớt bước, kiểm tra sau mỗi bước, và hỏi người trước việc khó hoàn tác.
* Luật đặt trong code; lời dặn trong prompt không phải là luật.
> Hệ thống đã chạy. Tháng sau, chất lượng tụt dần mà không có báo lỗi nào. Làm sao bạn biết?
--- en
? How can an agent do real work thousands of times without causing harm?
< Part 7 gave the agent loop. This lesson builds what surrounds it, because from here every step has consequences.
An agent handles a leave request in 10 steps, each right 95% of the time. Sounds good. But the task succeeds only if **every step** does, and 0.95 multiplied ten times leaves about 60%.

::fig cong-don-loi::

Three cures, in the order to try them:

1. **Fewer steps.** Whatever is always done the same way should be ordinary code. Many tasks that seem to need an agent need only a fixed workflow that calls a model once or twice.
2. **Check after each step.** Was the request submitted? Read it back. An error caught at once can be retried, and the curve in the picture stays almost flat.
3. **A checkpoint before anything hard to undo.** Sending email, deleting data, moving money: ask a person.

These rules belong in **code**, not in the prompt. "Do not submit more than 3 requests" is a favour asked in a prompt and a rule in code.

Two things are often forgotten: **saving state**, so that work can resume after a crash, and **preventing duplicates**, so that a retried step does not submit two requests.
* Errors multiply across steps: 95% per step leaves about 60% after 10 steps.
* Use fewer steps, check after each one, and ask a person before anything hard to undo.
* Rules live in code; a request in a prompt is not a rule.
> The system is live. A month later quality slowly drops, with no error message anywhere. How would you know?

=== van-hanh
--- vi
? Hệ thống đang chạy tệ dần mà không báo lỗi, làm sao phát hiện và sửa?
< Mọi bài trước giúp bạn đưa hệ thống ra chạy. Bài này giúp nó tốt lên sau khi đã chạy.
Trang web hỏng thì hiện "Lỗi 500", ai cũng thấy. Hệ LLM hỏng thì vẫn trả lời lễ phép, trôi chảy, và sai. Không ai gọi điện báo. Vì vậy bạn phải **chủ động đi tìm**.

::fig vong-van-hanh::

Đi một vòng với chuyện nghỉ phép:

1. Mỗi câu hỏi được **ghi lại đầy đủ**: tìm ra đoạn nào, prompt phiên bản mấy, trả lời gì.
2. Mỗi tuần lấy một mẫu ra đọc, cộng thêm các câu bị chê. Bạn thấy câu "12 ngày".
3. Đưa câu đó vào **bộ kiểm thử**, với đáp án 14.
4. Sửa phần nạp tài liệu, rồi chạy cả bộ để chắc rằng không làm hỏng chỗ khác.
5. Cho 1% người dùng thử, so với bản cũ. Ổn thì mở rộng, tệ thì quay lại ngay.

Sau vài tháng, bộ kiểm thử của bạn chứa mọi lỗi từng gặp. Đó là tài sản quý nhất, vì model sẽ được thay nhiều lần, còn bộ kiểm thử thì ở lại.

Nhìn lại, vòng này chính là phần đầu của khóa học ở quy mô lớn: đo sai bao nhiêu, tìm lỗi ở đâu, chỉnh một chút, rồi lặp lại.
* Hệ LLM hỏng trong im lặng, nên phải ghi vết và chủ động đọc mẫu.
* Mỗi lỗi thật thành một bài kiểm thử vĩnh viễn.
* Đưa bản mới ra từng phần nhỏ, luôn có đường quay lại.
> Bạn đã có đủ mảnh ghép. Bài cuối ráp tất cả thành một ứng dụng chạy được, từ trang giấy trắng tới lúc đo trên người dùng thật.
--- en
? The system is slowly getting worse with no error shown. How do we notice and repair it?
< Every lesson so far helped you launch. This one helps the system improve after launch.
A broken website shows "Error 500" and everyone notices. A broken LLM system still answers, politely, fluently, and wrongly. Nobody calls to report it. So you must **go looking**.

::fig vong-van-hanh::

Walk one round with the leave example:

1. Every question is **fully logged**: which chunks were found, which prompt version, what was answered.
2. Each week read a sample, plus the answers people disliked. You spot "12 days".
3. Add that question to the **test set** with the answer 14.
4. Fix the document loading, then run the whole set to be sure nothing else broke.
5. Release to 1% of users and compare with the old version. If fine, widen; if worse, roll back at once.

After a few months your test set holds every failure you have met. It is your most valuable asset: models will be replaced many times, but the test set stays.

Looking back, this loop is the start of the course at a larger scale: measure how wrong you are, find where the fault lies, adjust a little, repeat.
* LLM systems fail silently, so log traces and actively read samples.
* Every real failure becomes a permanent test.
* Release in small steps, always with a way back.
> You now have all the pieces. The final lesson puts them together into one working application, from a blank page to measuring with real users.

=== du-an-cuoi
--- vi
? Tự tay dựng một ứng dụng từ con số không thì làm gì trước, làm gì sau?
< Bài trước giữ hệ thống khỏe khi đã chạy. Bài này đi lại cả chặng đường một lần, để bạn tự đi được lần sau.
Người mới thường làm thế này: viết prompt, thử ba câu, thấy ổn, đưa ra dùng, rồi bất ngờ. Người có kinh nghiệm làm ngược lại: viết **bài thi** trước, rồi mới viết thí sinh.

Trong bài, ta dựng một trợ lý nội quy công ty. Bản đầu chỉ đúng 5 trên 14 câu. Không sao: đọc 9 câu sai là thấy ngay bốn nguyên nhân, và sửa từng cái một.

::fig bang-diem-du-an::

Hai chỗ trong hình đáng nhớ nhất:

- Ở v3, điểm tăng nhưng có một câu **đang đúng thành sai**. Mỗi lần sửa đều có thể làm hỏng chỗ khác, nên phải chạy lại cả bộ.
- Bản cuối đúng 14/14, nhưng gặp câu chưa từng thấy thì chỉ còn 6/10. Điểm tuyệt đối trên bài đã ôn không có nghĩa là giỏi.

Sau đó hệ thống ra gặp người thật, và câu hỏi đổi thành: làm sao đo được khi không ai đưa sẵn đáp án?
* Thứ tự: đề bài → bộ đánh giá → bản đơn giản nhất → đọc lỗi → sửa từng thứ.
* Luôn giữ một bộ câu hỏi chưa ai xem để biết mình tiến bộ thật hay học thuộc.
* Khi chạy thật: tìm lỗi bằng câu khả nghi, đo chất lượng bằng mẫu ngẫu nhiên.
> Bạn đã đi hết lộ trình chính, từ đếm từ tới một ứng dụng hoàn chỉnh. Giờ hãy tự làm một đề tài ở cuối bài. Muốn đi sâu hơn, chọn một bài trong mục "Đọc thêm"; muốn nhớ lâu, vào trang Ôn tập.
--- en
? When you build an application from nothing, what comes first and what comes next?
< The previous lesson kept a live system healthy. This one walks the whole road once, so that next time you can walk it alone.
Beginners tend to write a prompt, try three questions, like what they see, release it, and get a surprise. Experienced builders do the opposite: they write the **exam** first and the candidate afterwards.

In this lesson we build an assistant for company rules. The first version gets only 5 of 14 right. That is fine: reading the 9 wrong answers reveals four causes at once, and we fix them one by one.

::fig bang-diem-du-an::

Two places in the picture matter most:

- At v3 the score rises, yet one answer that was **right becomes wrong**. Any fix can break something else, so the whole set must be run again.
- The final version gets 14/14, but only 6/10 on questions it has never seen. Full marks on questions you revised do not mean you are good.

Then the system meets real people and the question changes: how do we measure when nobody hands us the answers?
* The order: brief → evaluation set → simplest version → read errors → fix one thing at a time.
* Always keep questions nobody has looked at, to know whether you improved or memorized.
* Once live: find errors among suspicious cases, measure quality on a random sample.
> You have finished the main path, from counting words to a complete application. Now build one of the projects at the end of the lesson. To go deeper, pick a "Read more" lesson; to remember for longer, visit the Review page.
