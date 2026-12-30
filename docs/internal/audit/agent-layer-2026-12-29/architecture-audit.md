# ToxAgent: Kiểm toán kiến trúc agent và trải nghiệm đầu ra

[Mục lục](../../../plans/agent-layer/README.md) · [Sổ tái lập](evidence-notebook.md) · [Đề xuất thiết kế sau kiểm toán](../../../plans/agent-layer/design-and-use-cases.md)

**Kết luận ngày 29/12/2026.** Nên giữ một agent điều tra có quyền chọn hành động, một lượt kiểm tra ngữ nghĩa tách ngữ cảnh khi cần và các công cụ khoa học do server kiểm soát. Phần cần thiết kế lại trước là đường đi từ câu hỏi đến dữ kiện được phép hiển thị. Server có thể biết đúng nguồn và đúng tình trạng kiểm duyệt, trong khi người đọc vẫn thấy liên kết sai, một phần bản nháp chưa được chấp nhận hoặc một thông báo thiếu chính con số họ cần.

Điểm đáng đầu tư nhất là tách **dữ kiện đã đối chiếu được với nguồn** khỏi **lời giải thích do model viết**. Đối với “Điểm hERG bao nhiêu?”, chỉ cần trả trường đã lưu. Đối với “Có nên tin nhãn này?”, hệ thống phải phân biệt dự đoán, phép đo đối chiếu, giới hạn và lý do vì sao chưa thể kết luận. Nếu model viết không đạt, người dùng vẫn phải nhận được dữ kiện đáng tin, chứ không nhận lại lời của bản nháp bằng một đường khác.

## Quyết định nên đưa ra ngay

Các lỗi dưới đây được tái hiện ngoại tuyến trên dữ liệu nghiên cứu, không phải tỷ lệ lỗi của người dùng thực. `D_on` là agent bật công cụ đối chiếu dự đoán với bằng chứng độc lập; `D_off` tắt công cụ đó. P0 là việc nên sửa trước khi dựa vào đầu ra, P1 là việc cải thiện chất lượng và chi phí sau khi giữ được tính toàn vẹn.

| Ưu tiên | Phát hiện có thể kiểm tra lại | Quyết định đề xuất |
|---|---|---|
| P0 | 57/57 bản nháp bị từ chối ở D_on có phần đầu nằm trong sự kiện tiến độ trước khi bị bác. Component log hiện tại render được các preview này. | Chỉ phát tên công đoạn, trạng thái và số đếm đã kiểm tra. Áp dụng cho dữ liệu đang truyền lẫn lịch sử phát lại. |
| P0 | Khi render lại 39 câu trả lời đã công bố có bật đối chiếu, 28/482 vị trí kiểm tra được có chip trỏ sang trường khác. Lỗi xuất hiện ở 20/39 câu trả lời. | Giữ liên kết claim ngay khi server điền giá trị. Không dò ngược từ chuỗi hiển thị. |
| P0 | Ở D_on, kết luận `proposed` xuất hiện dưới nhãn “Có thể nói” ở 14/14 hồ sơ gắn sau fallback trong chat và 21/21 trường hợp `partial_facts` khi mở Điều tra. Một ca trong nhóm này còn đưa lại lời bị chặn vào danh sách dữ kiện xác nhận. | Áp dụng cùng quy tắc công bố cho tin nhắn, hồ sơ, hình và bản xuất. Không tái dùng lời bản nháp khi chỉ được nêu dữ kiện. |
| P0 | Tình trạng đã kiểm tra, đủ bằng chứng và đã trả lời đúng câu hỏi đang được tính riêng nhưng chưa được trình bày nhất quán. Trong Study 4 D_on, 18/31 câu chốt nhãn mang trạng thái `evidence_insufficient`. | Hiển thị riêng kết quả mô hình, tình trạng bằng chứng và điều được phép kết luận. Không diễn giải dấu kiểm thành độ tin cậy khoa học. |
| P1 | Trên 40 câu thăm dò tự soạn, 11/20 câu chỉ đọc dữ liệu đi vào điều tra; 7/20 câu cần điều tra vào đường không có tìm kiếm và 2/20 hỏi nhầm về ứng viên thứ hai. | Tạo đặc tả yêu cầu trước khi đặt chỗ cho model. Đọc trường đã biết bằng code, giải thích bằng ngữ cảnh giới hạn, chỉ mở điều tra khi cần. |
| P1 | Tái dựng khớp kích thước và dấu vân tay các thành phần của 63/63 prompt reviewer. Thay khối bằng chứng lặp bằng tham chiếu giảm 75,33% tổng token ước tính của riêng các prompt này, khôi phục được toàn bộ JSON. | Thử nghiệm đối chứng dạng biểu diễn mới trước khi đổi model hoặc framework. Chưa suy ra giảm 75% tiền, thời gian hay token của cả hệ thống. |
| P1 | Trong 58/60 lượt, sau khi bản đối chiếu cuối đã được lưu, run còn kéo dài ít nhất 30 giây. Trung vị khoảng cách này là 54,41 giây. | Cho biết sớm phần nào đã được ghi nhận, tách khỏi phần diễn giải đang chờ duyệt. Không công bố trước nội dung chưa được phép. |

Nếu chỉ đủ nguồn lực cho hai thay đổi, hãy sửa **quyền công bố theo từng phần** và **định danh nguồn trong văn bản**. Cả hai đều có thể kiểm thử lại bằng dữ liệu có sẵn, không cần thay predictor. Sau đó có thể tách hai nhánh công việc độc lập: tối ưu câu hỏi đơn giản và giảm lặp ở reviewer.

**Kết luận về hiệu quả.** Trên 60 ca hERG cố tình chọn cân bằng theo lỗi của predictor, D_on chốt đúng 23/31 lần nhưng còn 29 ca không chốt. Cả 8 nhãn chốt sai đều ở nhóm công cụ chưa phân định được. Không có bằng chứng đủ mạnh để nói agent vượt model đơn. Đối chứng còn thiếu nhất là cho người đọc xem cùng thẻ bằng chứng, có và không có lời giải thích của LLM.

## Phạm vi và chất lượng bằng chứng

Bản kiểm toán dùng checkout `feat/answer-figures@325bf3ace4059b4de644ac2cbe07585c9e466d45`. Khi đối chiếu với `main@db3ccbb`, hai cây mã `backend/control/src` và `frontend/src` không khác nhau. Không đổi branch, không sửa mã ứng dụng, không dùng tài khoản thật, không gửi cấu trúc hay dữ liệu thử nghiệm ra dịch vụ model. Thay đổi về benchmark và tài liệu chưa commit trong working tree được xem là ngữ cảnh nghiên cứu, không đồng nhất với release.

| Loại | Phạm vi | Đọc kết quả thế nào |
|---|---|---|
| Code đang có | Theo đường đi từ API, bộ định tuyến, trạng thái, registry, vòng lặp, xác minh, công bố, sự kiện, React, report và in session; đối chiếu ADR, test và benchmark. | Tên hàm, kiểu dữ liệu và vùng dòng là điểm tìm lại trong checkout. Cấu hình mặc định không khẳng định cấu hình site đang chạy. |
| Phép đo ngoại tuyến mới | 40 câu có nhãn mong đợi, 11 biến thể chẩn đoán, registry có đủ provider giả, fixture fallback theo endpoint, dữ liệu đã lưu, render React phía server. | Đo hành vi hiện tại trên đầu vào đã biết. Không phải phiên thực với model mới, khảo sát người dùng, ảnh chụp giao diện hoặc tỷ lệ lỗi ngoài thực tế. |
| Vết chạy gốc | Ladder, vòng hai ngày 25/12: Study 2 có 72 dòng, Study 4 có 180 dòng. Khớp 48/48 và 120/120 run sản phẩm theo ID vào 18 cơ sở SQLite; các dòng của model đơn không có DB sản phẩm. | Chỉ tập hợp hợp lệ của nghiên cứu. Không trộn lượt cách ly do hạ tầng, không gộp hai nghiên cứu vào chung một mẫu độc lập. |
| Tái dựng | Dùng hàm hiện tại để dựng lại 14 fallback, 63 gói reviewer, 84 narrative đã công bố và các hồ sơ tương ứng. | Phân biệt nội dung lịch sử với cách code hôm nay xử lý dữ liệu đó. Không gọi lại model để thay đổi phán quyết. |
| Tài liệu và đối chứng | Tài liệu thiết kế agent, nghiên cứu rich output, báo cáo và protocol ladder, các bài về đánh giá hệ thống, tương tác người dùng và bằng chứng độc chất học. | Những gì đo trong repo không được gán cho nghiên cứu ngoài. Nghiên cứu ngoài dùng để chọn cách thiết kế và đánh giá. |

**Cách đọc ký hiệu.** `Q_bare` là model đơn; `D_off` là agent không có công cụ đối chiếu độc lập; `D_on` là agent có công cụ đó. Hai nhánh sản phẩm trong các DB được khớp dùng `strict-reviewed-v2`. “Narrative” ở đây là phần diễn giải của model đã được phát hành; “fallback” là phần thay thế do server dựng sau khi bản nháp không đạt; “facts-only” trong các bảng tách riêng trường hợp chỉ có dữ kiện, không có answer công khai. Hai loại cuối đều có thể mang `disposition=partial_facts`.

Các con số tự đo có thể kiểm lại bằng [Sổ tái lập kiểm chứng agent và output](evidence-notebook.md). Tìm `ROUTES` và `REG` cho định tuyến, `DATABASE` và `OVERLAP CURRENT` cho lỗi công bố, `CLAIM CHURN` và `DEDUP` cho reviewer, `TIMELINE` cho hiệu năng, `DRAFT PREVIEW`, `TRACE SSR`, `BOARD SSR` và `ssrWrong` cho React, `BY FINAL STANDING` và `COMMIT BY KNOWLEDGE` cho kết quả phân tầng. Dữ liệu gốc vẫn ở máy dự án; sổ không đóng gói database hay hội thoại của người dùng.

**Kiểm thử hiện tại.** Chạy lại test ngoại tuyến của control: 3.316 bài đạt, 1 bỏ qua, 5 không được chọn, 13 cảnh báo; Vitest jsdom: 310 bài đạt trong 53 file. Kết quả áp dụng cho working tree tại thời điểm chạy, gồm các thay đổi test và eval đã có từ trước. Các bộ này không thay thế phép dò xuyên lớp. Không chạy model, predictor hay nguồn dữ liệu thật, không thử PostgreSQL, không thao tác site đang dùng và không kiểm thử trình đọc màn hình. React SSR kiểm chứng nội dung được sinh ra trong HTML, không đo người dùng đã nhìn thấy gì, pixel trên màn hình hay chất lượng quyết định thực tế.

**Đọc theo nhu cầu.** Phần “Bốn đường làm thay đổi điều người đọc hiểu” dành cho sửa lỗi tức thời. Phần “Agent có làm người dùng quyết định tốt hơn không?” dành cho nghiên cứu. Phần “Kiến trúc đích”, “Trải nghiệm đầu ra” và “Thứ tự triển khai” có thể dùng trực tiếp để tách công việc. Tên module và kiểu dữ liệu ở các phần đề xuất là phác thảo, không mô tả tính năng đã triển khai.

## Hệ thống thực sự đang chạy theo kiến trúc nào?

### Một control plane, nhiều đường xử lý

ToxAgent không còn là một dãy bot chuyên môn lần lượt chuyển văn bản cho nhau. Control plane quyết định ai được làm gì và cái gì tồn tại sau khi model kết thúc; model chỉ lựa chọn hành động trong giới hạn đã được giao. Bên cạnh hội thoại còn có dự đoán thuần, nhận diện cấu trúc, hồ sơ nghiên cứu, báo cáo khoa học và bản in phiên.

```text
Người dùng
  |-- Quick Predict ------------------> predictor --> kết quả không cần agent
  |
  +-- Session / Composer
        -> SubmitMessage: kiểm tra, chống gửi trùng, chọn đối tượng, intent
        |-- phân tích / batch / OCR / hỏi rõ / ngoài phạm vi: code
        |-- phân tích mới kèm câu hỏi: snapshot trước khi gọi model
        |-- build_report: OrchestratedReportBuild, checkpoint theo stage
        |                 -> tổng hợp bằng LLM -> compiler + kiểm tra -> report
        +-- decision_support
             -> scheduler / lease -> mở scientific case
             -> route + goal contract + case view + profile
             -> Pydantic AI investigator, có thể gọi nhiều lần
                   |-> ToolRunner -> artifact, nguồn, phép tính, case
                   +-> submit_grounded_answer
             -> kiểm tra cấu trúc / trường / số / dẫn chứng / giới hạn
             -> kiểm bằng code hoặc reviewer -> sửa có giới hạn -> kiểm lại
             -> policy công bố -> answer / facts-only / không công bố
             -> message + run result + dossier + sự kiện
             -> transcript / thẻ nguồn / hình / màn Điều tra / bản in
```

Điểm kiểm tra trong code: `api/app.py:289-355`, `application/conversation/submit_message.py:261-321,382-466`, `harness/gateway/runtime_gateway.py:93-223`, `application/report/dispatch.py:184-211,340-418`. Các đường dẫn backend rút gọn trong tài liệu tính từ `backend/control/src/toxagent`, các component tính từ `frontend/src`.

### Ai có quyền quyết định?

| Thành phần hiện tại | Model hay code | Vào, ra, công cụ chính | Khi không đủ điều kiện |
|---|---|---|---|
| Composer, chọn subject và admission | React và Python | Đề xuất SMILES, nhận text/ảnh, chọn analysis hoặc screening, đóng băng binding, hạn mức, message ID. | Hỏi lại khi lựa chọn thực sự mơ hồ. Gợi ý SMILES không phải xác nhận cấu trúc. |
| Predictor và OCR | Dịch vụ chuyên biệt, không phải chatbot | Snapshot có endpoint, assay, điểm, ngưỡng, model, provenance; OCR là một đường riêng. | Không thay endpoint vắng bằng endpoint khác. Cần cho người dùng xác nhận cấu trúc không chắc. |
| Router và lập mục tiêu | Code | Intent chọn pipeline; serving route chọn phạm vi; `GoalContractV1` ghi subject, endpoint, câu hỏi, công cụ, budget, điều kiện dừng. | Hỏi thiếu gì, hoặc chỉ cho phép đọc. Bộ từ hiện chưa bao phủ đủ các cách hỏi. |
| Investigator | Một agent Pydantic AI trong tiến trình control, model do session chọn trong danh sách cho phép | Đọc case, nêu hành động ứng viên, đọc dữ liệu, tìm nguồn, cập nhật hồ sơ và nộp draft. | Giới hạn model request, tool, thời gian; text tự do không phải bản trả lời được chấp nhận. |
| Bộ lập bước `plan_next_action` | Model đề xuất; code chấm thứ tự | Ưu tiên sai phạm vi, yêu cầu quyết định, nguồn tiếp cận được, tái sử dụng, ngân sách. Trả hành động được chọn. | Đây là khuyến nghị thực thi: model vẫn phải gọi tool. Ghi hành động được chọn chưa chứng minh đã làm. |
| Bằng chứng và phép tính | Code, adapter nguồn; model có thể chọn và đọc tài liệu | Các lần truy vấn, bản ghi, đoạn đã đọc, quan sát, ràng buộc đơn vị/phạm vi. Đối chiếu hERG tách khỏi đánh giá độ tin cậy của model. | Không tìm thấy, không đọc được, không được phép và không so sánh được là bốn tình huống khác nhau. |
| Hard validator | Code | Resolver tạo ID và giá trị, kiểm tra số, nguồn, phạm vi cấm và giới hạn phải nêu. | Theo mặc định có hai lần nộp ban đầu kể cả lần sửa kỹ thuật. Hết lượt có thể chuyển fallback. |
| Reviewer | Code cho trường/phép tính phù hợp; lượt model riêng cho phần cần hiểu ngữ nghĩa | `review_bundle` do server dựng; reviewer chỉ có `submit_claim_review`. | Một lần sửa ngữ nghĩa có giới hạn và kiểm lại; kết quả tùy policy, không phải mọi lỗi đều có bản diễn giải. |
| Release và ghi hồ sơ | Code | Phân biệt văn bản được công bố, dữ kiện, trạng thái kiểm chứng và kết luận hồ sơ. | Đây là nơi phải chặn cả phần bổ trợ, không chỉ endpoint lấy answer. |
| Report | Workflow do code điều khiển; model ở giai đoạn synthesis | Kết quả dự đoán, dữ kiện, dẫn chứng và dossier được tổng hợp; compiler sở hữu các phần chuẩn hóa. | Có checkpoint, gap và trạng thái hoàn thành còn thiếu dữ liệu. Không đồng nhất với in session. |

**Điểm mạnh nên giữ.** `InProcessProvider` tạo một vòng lặp cho từng lần dispatch; một dispatch không tương đương một lần gọi model. Reviewer được tách ngữ cảnh nhưng resolver vẫn chọn model theo cùng cấu hình run. Đây là độc lập về vai trò và dữ liệu đưa vào, không phải hai nguồn chuyên môn độc lập. Kiến trúc này phù hợp với phân biệt giữa workflow cố định và agent động trong [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents).

**Điểm gây cảm giác tạp nham.** Một lượt đồng thời có câu hỏi gốc, danh sách `must_answer`, propositions, ledger của hành động, kết luận hồ sơ, bản trả lời, trạng thái bằng chứng, lý do dừng, kết quả công bố và bản trình bày. Mỗi đối tượng có lý do tồn tại, nhưng chưa có một đối tượng duy nhất trả lời được câu hỏi: “Với phiên bản dữ kiện này, người dùng nào được nhìn thấy phần nào và vì sao?”. Việc thay framework không tự giải quyết câu hỏi đó.

### Các hướng dẫn cũ đã lỗi thời

| Nhận định dễ gặp | Hiện trạng đã kiểm tra | Hệ quả |
|---|---|---|
| “Hễ sửa một claim là mở lại cả 23 tool.” | Điều tra đủ provider có 24; repair của full profile đã còn 4, có prompt riêng. Repair của đường đọc giữ profile đọc. | Đừng xây lại bước thu hẹp đã có. Xử lý việc phải gửi lại cả draft và cả gói bằng chứng. |
| “Hỏi hERG mà contract bỏ trống endpoint.” | `endpoint_named` đã nhận tên endpoint đúng từ điển. Yêu cầu con, assay, đối tượng so sánh và ý định nguồn vẫn có thể bị bỏ sót. | Không thêm một regex hERG nữa. Tách các trường ngữ nghĩa của yêu cầu. |
| “Fallback luôn mất kết quả đối chiếu.” | Dữ liệu cũ đúng là không có mã verdict trong 14 đoạn fallback. Hàm hiện tại đưa verdict vào 14/14 lượt dựng lại. | Vấn đề còn lại là chọn phiên bản, hiển thị số và giới hạn công bố của hồ sơ. |
| “UI không có văn bản và hình có cấu trúc.” | Đã có heading, bảng, summary, sơ đồ, biểu đồ ngưỡng tương tác, hình tĩnh, dẫn chứng, dossier và in phiên. | Nên hợp nhất thông tin và nguồn, không thêm mặc định một panel nữa. |
| “Mọi môi trường đều chạy strict và cùng ngân sách.” | Mặc định code là `legacy`; cấu hình `public-local` đặt strict v2. Preset budget riêng không mặc nhiên được bật. | Báo cáo khoa học và kiểm thử phải ghi đích danh policy, provider, budget và phiên bản. |

Các đoạn đối chiếu đặc biệt đáng đọc là `application/investigation/router.py:276-310`, `goal_contract.py:203-266`, `harness/gateway/release.py:316-379`, `validation/fallback.py:85-188` và `platform/config.py:81-116`. Nhiều bình luận trong repo còn mô tả quá trình chuyển đổi, trong khi `platform/flags.py` đã đưa nhiều flag vào `RETIRED`. Quyết định nên dựa trên wiring, test và manifest thực thay vì sơ đồ lịch sử.

## Bốn đường làm thay đổi điều người đọc hiểu

### Bản nháp đi vào nhật ký trước khi có quyết định công bố

Đường chat không đưa token trả lời thô của investigator thẳng vào message. Tuy nhiên, lần nộp answer cũng là một lần gọi tool. `ToolRunner` tạo bản xem trước JSON tối đa 240 ký tự ở `tool.started`, trước khi handler xác minh nội dung. Trường `answer_markdown` có thể đứng ngay đầu chuỗi. Reducer giữ chuỗi đó trong `entry.args`. Khi dữ liệu bị cắt, `argsSummary` có thể dùng nguyên preview làm nội dung hiển thị. `RunTrace` mở mặc định khi run đang làm việc; tùy chọn developer ở đây kiểm soát liên kết chi tiết, không phải toàn bộ log.

| Study 4, từng nhánh 60 run | D_on | D_off |
|---|---:|---:|
| Sự kiện bắt đầu nộp câu trả lời có preview chứa `answer_markdown` | 122 | 108 |
| Draft được lưu, tái tạo khớp preview và có ít nhất 40 ký tự đầu của văn bản | 120/120 | 108/108 |
| Draft bị bác có preview khớp đứng trước sự kiện bác cùng generation | **57/57** | **52/52** |
| Run có ít nhất một tình huống như vậy | 43 | 39 |
| Trong đó, cuối cùng không phát hành narrative | 18 | 15 |
| Preview xuất hiện ở text node khi đưa event qua reducer và render `RunTrace` ở trạng thái đang chạy | 122/122 | 108/108 |

Đây là hai phép kiểm độc lập: đối chiếu thứ tự và chuỗi trong DB; sau đó đưa từng event thật vào component hiện hành. Có hai lượt D_on thừa một `tool.started` so với draft lưu, không gán hai call đó thành draft mới. Không khẳng định chính câu sai nằm trong 240 ký tự đầu, mọi người đọc được hết chuỗi bị cắt theo CSS hay có truy cập ngoài phạm vi phiên. Vấn đề là khả năng nhìn thấy nội dung trước khi hệ thống quyết định được phép nói gì.

**Cách sửa.** Không chuyển tiếp tham số của tool nộp answer, review, cập nhật hồ sơ hay tổng hợp báo cáo qua sự kiện tiến độ. Dùng danh sách trường công khai được phép theo loại sự kiện, không dựa vào cắt chuỗi hay ẩn CSS. Áp dụng cùng phép chiếu ở SSE và API đọc lại lịch sử, kể cả event đã ghi từ trước. Đổi log “đang suy nghĩ” thành mốc công việc đã xảy ra; không đưa lập luận chưa kiểm chứng hoặc bản báo cáo nháp vào luồng tiến độ. Không xóa dấu vết kiểm toán nội bộ theo cách làm mất khả năng truy nguyên.

Điểm dò: `tools/runner.py:106-117,201-215,461-481`, `application/conversation/submit_answer.py:326-365`, `api/routes/events.py`, `store/sessionEventsReducer.ts:232-267`, `transcript/Transcript.tsx:143-160` và `transcript/RunTrace.tsx:68-84,187-204,267-304`. Các đường dẫn frontend ngắn bắt đầu bằng `store/`, `transcript/`, `answer/` và `print/` tính từ `frontend/src/features/workbench/`.

### Giá trị hiển thị đúng nhưng liên kết sai trường

Backend đã biết chính xác `{{local_ref}}` nào thuộc `claim_id` nào trước khi thay placeholder bằng giá trị. Sau phép thay, frontend lại quét toàn bộ Markdown để tìm chuỗi `rendered_value`, thử chuỗi dài trước và chỉ gắn từng claim một lần. Nếu hai trường đều là `found`, thứ tự của claim và thứ tự của câu có thể khác nhau. Vấn đề không nằm ở xác suất dự đoán hay việc model chọn sai bài báo.

| Phép đối chiếu trên Study 4 | Bật đối chiếu D_on | Tắt đối chiếu D_off |
|---|---:|---:|
| Câu có diễn giải đã công bố, tái dựng khớp Markdown đã lưu | 39/39 | 45/45 |
| Câu có ít nhất hai claim có cùng giá trị dài từ hai ký tự | 38/39 | 0/45 |
| Tổng số chip dựng được qua React SSR | 583 | 179 |
| Vị trí chip trùng đúng khoảng của placeholder có giá trị, đủ để kiểm tra | 482 | 153 |
| Chip mang sai ID và khác observation hoặc field so với placeholder | **28/482** | 0/153 |
| Câu có ít nhất một sai khớp đã xác nhận | **20/39** | 0/45 |

Trong một ca, placeholder chỉ trạng thái của dữ kiện về chính đối tượng `rungs.measured_here.state` nhưng chỉ số chip được render lại thuộc `rungs.measured_nearby.state`, tức dữ liệu của đối tượng gần giống. Cùng chữ không có nghĩa là cùng bằng chứng. Tỷ lệ 28/482 bằng 5,81% trên phần vị trí kiểm được; không suy ra 5,81% số liệu sai hay 51% mọi lượt sử dụng đều lỗi. Phần không có vị trí tương ứng không bị tính là đúng hay sai.

**Cách sửa.** Khi xử lý placeholder trong `validation/answer/claim_resolver.py:284-347`, tạo danh sách phần tử văn bản và tham chiếu, giữ nguyên `claim_id` cho mỗi lần xuất hiện. Có thể giữ Markdown để tương thích nhưng không dùng phép dò lại chuỗi của `features/workbench/lib/answerMarkdown.ts` làm chứng cứ. Khi mất ánh xạ ở bản cũ, hiển thị giá trị và nguồn tách rời; đừng đoán nguồn. Nếu dùng offset, phải quy định cách đếm ký tự giữa Python và JavaScript; dùng node tham chiếu có ID thường ít sai hơn.

Các ca hồi quy tối thiểu nên bao gồm hai giá trị bằng nhau xuất hiện theo thứ tự ngược, `direct` nằm trong `indirect`, số một chữ số, số dùng dấu phẩy thập phân, cùng một claim được nhắc hai lần và tham chiếu trong bảng. Trong 583 marker D_on có 9 marker ở 7 câu nằm sát ký tự cấu thành từ. Đó là cờ cần xem lại, không cộng thêm vào 28 sai khớp. Danh sách nguồn của bài báo dùng `citation_ids`, khác cơ chế liên kết từ giá trị sang claim. Không gọi 28 trường hợp trên là 28 trích dẫn bài báo giả.

### Fallback đáng tin ở bản chính nhưng kết luận dự thảo quay lại trong hồ sơ

Ở chính sách strict, `update_scientific_case` ghi kết luận dự thảo là `proposed`. Nhánh tổng hợp báo cáo biết dùng kết luận được phát hành trước đó thay vì dự thảo. Trong chat, một fallback có `answer_ref` và `dossier_ref`; `Transcript` gắn `DossierBlock` bên dưới. Component này đọc thẳng `conclusion.can_say` và đặt nhãn “Có thể nói”, không kiểm tra trạng thái `proposed`.

| Dữ liệu D_on, nhóm không công bố narrative | Số lượt | Có kết luận proposed có nội dung | Render phần “Có thể nói” của bản đề xuất trong nhánh chat | Còn nội dung này qua bộ chiếu report |
|---|---:|---:|---:|---:|
| Fallback có answer_ref | 14 | 14 | **14** | 0 |
| Bị giữ sau review, không có answer_ref | 7 | 7 | 0, nhánh này không gắn DossierBlock | 0 |

Đã kiểm tra các part của message đã lưu, tái sử dụng chính dossier làm dữ liệu truy vấn đã nạp, rồi render `DossierBlock` bằng React SSR. Kiểm tra riêng màn Điều tra bằng cách đưa state qua `ScientificCaseV1.from_dict(...).to_dict()`: 21/21 kết luận khớp state gốc và mang `proposed` có nội dung. Khi nạp case vào `InvestigationBoard`, **21/21** có nhãn “Có thể nói” và ít nhất một dòng từ bản đề xuất, kể cả 7 lượt không có `answer_ref` trong chat. D_off cũng có 14/15 lượt `partial_facts` hiện đề xuất trên màn này, trong đó 12 hiện ở hồ sơ dưới câu trả lời.

Điều này xác nhận hành vi của component khi mở đúng case, không xác nhận mọi người dùng đã nhìn thấy. Kết luận `proposed` không nhất thiết sai và không đồng nhất với toàn bộ bản nháp bị từ chối. Lỗi là nhãn trình bày làm mất trạng thái chưa công bố. Nếu chỉ đóng `DossierBlock` trong chat, một nhánh hiển thị khác vẫn giữ nguyên lỗi.

**Cách sửa.** Dùng chung bộ chọn kết luận được tin cậy của `scientific_case_service.report_dossier_view` và `case_view.build` cho chat, Điều tra, bản in và các lần gọi tiếp theo. Không có kết luận đã công bố thì ghi “Chưa có kết luận được duyệt”; nếu dùng bản trước phải ghi phiên bản và tiền đề nào đã thay đổi. Chỉ hiển thị bản đề xuất tại nơi dành cho đánh giá, có nhãn riêng. Không sửa bằng cách xóa lịch sử nghiên cứu.

Điểm kiểm tra: `tools/definitions/scientific_case.py:289-295`, `application/investigation/scientific_case_service.py:419-452`, `api/routes/cases.py:62-67,115-126`, `transcript/Transcript.tsx:243-300`, `transcript/DossierBlock.tsx:27-71` và `investigation/InvestigationBoard.tsx:297-318,366-398`. Chú ý kiểm thử cả hai nhánh có và không có `answer_ref`.

### Dữ kiện được phép không đồng nghĩa lời diễn giải được phép

Với ca `h4-038`, trường `rungs.recorded_here.state` có giá trị `unavailable`. Reviewer chấp nhận việc trường này mang trạng thái đó nhưng đánh dấu `partially_supported` vì câu mô tả còn gán thêm ý nghĩa mà nguồn không xác nhận. Cả thông điệp trợ lý đã lưu lẫn khi dựng lại bằng hàm hiện tại đều chứa chính đoạn diễn giải này trong phần dữ kiện xác nhận.

Bộ lọc `confirmed_facts` chọn theo loại claim, observation và giá trị đã render, sau đó sao chép cả `claim.text`. `incomplete_result_text` ghép text với value. Trong 7 lượt chỉ có dữ kiện có 117 mục; 51 mục đã chứa chuỗi giá trị trong phần text. Kiểm tra chuỗi này chỉ là tín hiệu dễ lặp, không khẳng định cả 51 mục đều sai. Có một ca trùng hẳn text và value với claim chưa được giải quyết, đã kiểm tra riêng nội dung.

**Cách sửa.** Tạo `PublicFact` từ đối tượng gốc bằng mẫu do server sở hữu. Ví dụ đúng là “Nguồn này chưa truy cập được trong lượt kiểm tra”, không phải diễn lại suy đoán về điều nguồn đó sẽ chứng minh. Chỉ đưa vào phần xác nhận khi có thể tự dựng nhãn, giá trị, đơn vị, điều kiện, giới hạn và tham chiếu. Không tái sử dụng `claim.text` bị chặn; nếu cả trường cũng không xác minh được thì bỏ trường. Kiểm tra lại các claim phụ thuộc trước khi công bố phần còn lại.

Điểm kiểm tra: `harness/gateway/release.py:425-518,606-621` và `harness/gateway/completion.py:302-350,438-457`. Phần “chỉ có dữ kiện” cần test riêng ở mức message và thành phần hiển thị, không chỉ kiểm tra status của run.

### Vấn đề đi kèm: khi đã có con số, bản thay thế vẫn có thể không nói ra

Phần fallback dự đoán dựng `claims` rồi dùng đoạn `_MESSAGE` tĩnh hứa sẽ cho xem số liệu. `AnswerRenderer` chỉ liên kết giá trị đã xuất hiện trong Markdown, không tự tạo một bảng giá trị dự đoán cho các claim còn lại. Nhánh có `answer_ref` được ưu tiên hơn `text` ở cả chat và bản in. Việc một số nằm trong dữ liệu trả về không bảo đảm nó xuất hiện trong phần người dùng đang đọc.

| Kiểm tra ngoại tuyến | Kết quả | Diễn giải |
|---|---|---|
| 14 fallback D_on cũ | 0/14 đoạn Markdown cũ có mã verdict, nhưng 14/14 bản dựng lại có claim verdict. | Phần sửa cũ có tác dụng. Không dùng nhược điểm lịch sử để mô tả sai code mới. |
| Cùng 14 fallback dựng lại | 14 claim số; 0/14 đoạn chứa chính giá trị số dự đoán ấy. | Không có số trong thân Markdown. Không suy ra mọi thẻ khác trên trang đều thiếu số. |
| Fixture chỉ hERG | Có score và label, không có ngưỡng trong bộ claim chính. | Khi câu hỏi là ngưỡng, dữ liệu trả thay vẫn không trúng đích. |
| Fixture chỉ Tox21 | Không có claim chính nào dù có prediction. | Danh sách `_PRIMARY_FIELDS` chỉ liệt kê hERG và ClinTox. Cần trình bày theo assay thực có, không tự gộp. |
| Fallback có nhiều bản đối chiếu | 8/8 chọn observation không phải bản cuối; 1/8 khác dữ liệu một số tầng, không ca nào đổi verdict trong nhóm này. | Rủi ro thật về phiên bản, chưa phải bằng chứng tám kết luận sai. |

`_build_fallback` lấy observation theo analysis, SQL sắp tăng dần theo `created_at`; `build_fallback_answer` lấy cái đầu tiên khớp run. Trong khi đó, bộ dựng hình ưu tiên observation mà answer trích. Nên đóng băng rõ `standing_ref` còn hiệu lực khi công bố; chọn bản hoàn tất hợp lệ cho đúng subject, phạm vi, phiên bản và mục tiêu, chứ không đơn giản đổi `first` thành `last` trong mọi trường hợp. Bản mới có thể là lần refresh thất bại.

Đầu ra mong muốn là một bảng ngắn do server dựng từ đúng trường đã yêu cầu, có nguồn, giới hạn và lý do thiếu, hay một câu cụ thể nếu không có dữ kiện phù hợp. Không nên yêu cầu người dùng diễn đạt lại khi dữ liệu họ xin đã có. Điểm dò: `application/conversation/submit_answer.py:865-869`, `persistence/sql/repositories/analyses.py:92-108`, `validation/fallback.py:22-42,85-188`, `report/answer_visuals.py:standing_observation` và `answer/AnswerRenderer.tsx`.

## Từ câu hỏi đến kế hoạch hành động

### Hai bộ định tuyến trả lời hai câu khác nhau

`application/conversation/router.py` nhận diện người dùng muốn tạo phân tích, xem lời giải, hỏi tài liệu, tạo báo cáo hay cần hỏi rõ. Các hint cũ như `ask_report` và `research_evidence` cùng hội tụ về `decision_support`. Sau đó `application/investigation/router.py:190-310` lại đọc câu gốc để chọn mức điều tra. Tầng hai không nhận một biểu diễn đầy đủ về ý định nguồn, phủ định và đối tượng so sánh từ tầng một.

| Route hiện hành | Công cụ có thể dùng | Điều đáng chú ý |
|---|---|---|
| `read_explain` | Profile đọc: 13 tool trong cấu hình đầy đủ. | Vẫn cần model và phải nộp toàn bộ dạng trả lời. Có thể đọc tài liệu đã giữ; không có tool tìm nguồn mới. |
| `investigate` | Profile đầy đủ: 24 tool trong cấu hình đầy đủ. | Được chọn cả khi có tín hiệu đánh giá lẫn khi không khớp mẫu nào. Không phải mọi lần vào đây đều gọi đủ 24 tool. |
| `update` | Cùng profile đầy đủ, thêm tiền đề mới hoặc claim cần xét lại. | Tiền đề thực sự thay đổi là tín hiệu mạnh. Một cụm từ gợi ý cập nhật thì chưa đủ để ghi nhận giá trị mới. |
| `compare_batch` | Profile đầy đủ và yêu cầu so ứng viên theo tiêu chí. | Chỉ đúng khi người dùng so các chủ thể. So score với ngưỡng hoặc dự đoán với y văn vẫn là một chủ thể. |
| `undetermined` | Dùng lại profile đọc, thêm câu cần làm rõ vào contract. | Khác với câu hỏi làm rõ ở admission vốn không cần model. Cần đưa một số trường hợp trở lại admission. |

Việc đóng băng chủ thể là đúng và cần được giữ. Nhưng danh sách hiển thị ở `SubjectSelector` xoay quanh phân tích đang active và các screening, còn `_session_candidates` xét thêm các phân tích lịch sử, lọc trùng theo cấu trúc trong tối đa 50 phân tích. Do đó số ứng viên dùng để định tuyến không đồng nghĩa số ứng viên người dùng đang chọn. Không nên lấy toàn bộ session làm tập so sánh mặc định.

### Thử 40 câu Việt và Anh

Tất cả câu thử có đúng một analysis được chọn, có artifact, không có tiền đề mới. Nhóm đọc chỉ cần thông tin trong artifact; nhóm điều tra cần nhận định hoặc truy cập nguồn ngoài. Các câu cố tình bao gồm cách hỏi ngắn, từ đồng nghĩa, phủ định và cụm so sánh khó. Nhãn được đặt theo nhiệm vụ trước khi chạy, chưa có người thứ hai gán nhãn.

| Kỳ vọng | Số câu | `read_explain` | `investigate` | `undetermined` | Đúng ý định trong bộ dò |
|---|---:|---:|---:|---:|---:|
| Chỉ đọc, tiếng Việt | 10 | 4 | 6 | 0 | 4 |
| Chỉ đọc, tiếng Anh | 10 | 5 | 5 | 0 | 5 |
| Điều tra, tiếng Việt | 10 | 4 | 5 | 1 | 5 |
| Điều tra, tiếng Anh | 10 | 3 | 6 | 1 | 6 |

Có hai loại thiệt hại khác nhau: đi nhầm đường nặng làm người dùng đợi và có thể tốn hạn mức; đi nhầm đường nhẹ làm agent thiếu công cụ để đáp ứng yêu cầu. Không lấy 20/40 làm accuracy chung. Bộ này dùng để tạo test hồi quy; muốn đo tỷ lệ thật phải lấy mẫu độc lập từ truy vấn được phép sử dụng.

| Câu hỏi | Hành vi đã tái hiện | Cách hiểu tốt hơn |
|---|---|---|
| “Điểm hERG?” | `default_investigate` | Một số đã lưu. Chỉ cần đọc score cùng nhãn và ngưỡng tương ứng. |
| “Chỉ đọc xác suất hERG, không tìm thêm bằng chứng.” | `source_wording` đưa vào điều tra. | Phủ định giới hạn kênh truy xuất. Không tự động gọi dịch vụ ngoài. |
| “Giá trị hERG trên ChEMBL là bao nhiêu?” | `read_explain` | Nguồn được chỉ đích danh khác dự đoán. Nếu chưa có bản ghi đúng nguồn thì cần quyền tìm hoặc phải nói không có. |
| “Cho mình xem trích dẫn từ Europe PMC.” | `read_explain` | Phân biệt trích dẫn đã lưu và yêu cầu lấy thêm. Tầng intent biết một số cụm mà tầng serving không biết. |
| “So sánh kết quả hERG với bằng chứng đã công bố.” | `undetermined` với một ứng viên. | `compare_axis=prediction_vs_evidence`, không yêu cầu phân tử thứ hai. |
| “Tôi có nên tin kết quả hERG không?” | `update` vì khớp “tôi có”. | Câu hỏi về độ đáng tin, không có giá trị mới. |
| “hERG là gì?” trong phiên trống | `clarification_required`, đề nghị nhập cấu trúc. | Có thể là câu hỏi khái niệm, không cần tự gắn một phân tử. |
| “Bằng chứng về hERG là gì?” trong phiên trống | Có thể nhận `subjectless_research` nhưng hàm tạo yêu cầu standing vẫn thêm nhiệm vụ kiểm dự đoán nếu tool có mặt. | Không có snapshot thì không đưa nghĩa vụ kiểm dự đoán vào contract. Đây là xung đột đặc tả, không khẳng định model đã gọi sai. |

Ở ví dụ cuối, `standing_question` kiểm route, tên endpoint và tên tool, không tự kiểm tra prediction có tồn tại. Trong khi đó `tools/definitions/primitives._assay_subject` yêu cầu analysis phù hợp, và `SUBJECTLESS_RESEARCH_POLICY` bảo model rằng không có dự đoán để đọc. Không nên giải quyết mâu thuẫn này bằng cách viết thêm một câu vào system prompt.

### Một goal contract chưa chắc đã là một nhiệm vụ kiểm chứng được

Tầng `requirements` hiện chỉ suy diễn loại dữ liệu cần và khoảng trống ban đầu cho cụm `margin`. Trong Study 4 D_on, 60/60 câu đầu `q1` không có `needs`. Điều đó **không** có nghĩa là toàn bộ contract trống: có thể có câu bổ sung về hERG, câu mang từ lượt trước hoặc câu yêu cầu xem lại tiền đề. Vấn đề là không thể nhìn danh sách claim và biết chắc từng ý người dùng hỏi đã được trả lời hay đã được từ chối có lý do.

- **Phân rã câu hỏi:** `goal_contract.build` đưa tối đa 500 ký tự của câu gốc vào q1. Model còn nhận tin nhắn qua `RuntimeTurn.user_message`; không thể nói toàn bộ tin nhắn bị cắt. Tuy nhiên q1 dạng câu tự do không thể thay checklist cho một yêu cầu nhiều phần.
- **Tên khác và song ngữ:** `endpoint_named` nhận tên endpoint từ danh mục, không tự tạo slot assay hoặc ánh xạ mọi tên đồng nghĩa. “Biên an toàn” và “margin” không cho cùng `needs`. Trước khi dùng từ điển đồng nghĩa cần khóa nghĩa vào endpoint, assay, chủ thể và bản cấu hình.
- **Tín hiệu bằng chứng:** Khi đặt `has_measurement`, code tìm một mục ledger ngoài nhóm dữ kiện artifact. Một bản ghi bên ngoài chưa chắc là phép đo trực tiếp, cùng phạm vi, có giá trị và đơn vị dùng được. Đổi điều kiện thành truy vấn có kiểu; giữ rõ nguyên nhân thiếu.
- **Bộ lập bước:** `decision_loop.rank` dùng thứ tự ưu tiên và prior viết tay, không phải xác suất đã hiệu chỉnh. `fits_budget` là một tiêu chí xếp hạng chứ không phải cơ chế thực thi ngân sách. `ToolRunner` mới là chốt thực thi.
- **Bằng chứng phản biện:** `mark_counter_evidence` dựa vào từ “counter” trong lý do của một hành động được chọn. Việc ghi nhận xảy ra ở tool lập kế hoạch trước lúc tool thật trả kết quả. Đây chỉ là ý định. Cần phân biệt `proposed → executed → observed → assessed`, gắn `tool_call_id` và receipt. Trong 60 run, có 59 run gọi tool lập bước, 54 có action trong ledger, 12 có danh sách lời giải thích cạnh tranh và 3 có mục phản biện trong ledger này. Không suy ra chỉ 3 run đã xem bằng chứng ngược.

Điểm dò: `harness/gateway/context.py:37-58,94-182`, `application/investigation/goal_contract.py:203-371`, `decision_loop.py:124-140,148-238`, `tools/definitions/decision_loop.py:90-139`. Quan sát quan trọng là **lập kế hoạch, làm việc và chứng minh đã làm là ba việc khác nhau**. Chúng cần chung mã tham chiếu, không cần ba agent.

## Bộ nhớ, truy xuất và độ tin cậy khoa học

### Phân biệt lịch sử trò chuyện, hồ sơ và bằng chứng

| Lớp | Đang có | Nên thay đổi |
|---|---|---|
| Bộ nhớ làm việc | Hướng dẫn nền, tool schemas, checkpoint, case view, tham chiếu được ghim và các tin nhắn gần đây. | Chỉ gửi đúng phần cần cho lượt này; tách dữ liệu động khỏi chỉ dẫn tĩnh và đo riêng từng phần. |
| Lượt chạy | Run, decision state, draft, review, tool receipt, usage và kết quả công bố. | Chốt cùng một `release_snapshot_id` cho khung trả lời, trạng thái và hình; phân biệt lần thử và lần sửa. |
| Hồ sơ theo chủ thể | Scientific case, thao tác có kiểu, phiên bản dữ kiện do nhà nghiên cứu nhập, giả thuyết, nguồn, bất định và quan hệ phụ thuộc. | Giữ lịch sử; khi tiền đề đổi chỉ xét lại các claim thực sự mất căn cứ, chỉ tin kết luận đã công bố cho đúng phiên bản. |
| Phương pháp | Sáu skill có manifest, được liệt kê theo profile và capability; model tự đọc khi cần. | Điều kiện bắt buộc phải ở code hoặc contract. Chỉ mở phương pháp phù hợp câu hỏi; đừng xóa skill vì chưa đo đúng loại tác vụ. |
| Tri thức ngoài | Bản ghi đã nhận, passages, phạm vi, quan hệ với nhận định. | Một bản ghi có thể dùng lại; đánh giá liên quan và mức hỗ trợ phải làm theo subject, endpoint và câu hỏi hiện tại. |

Có cơ chế chọn lại các quyết định trước theo chủ thể, giữ tham chiếu thay vì nhét nguyên artifact vào model. Tuy vậy, context lấy tối đa 100 message và render tối đa 12 message gần đây của session; xem tối đa 20 decision state trước; lấy 5 bản ghi accepted trước khi lọc các ID liên quan khi có lịch sử. Inventory cũng lấy một danh sách ngắn ở mức session. Hai hệ quả cần đo là tài liệu đúng chủ thể bị khuất sau khi đổi chủ thể, và văn bản cũ làm model hiểu nhầm “nó” đang chỉ đối tượng nào. Đây là rủi ro ngữ cảnh, không phải bằng chứng có truy cập chéo tài khoản.

Đề xuất truy xuất theo khóa `(session, subject, snapshot, endpoint, task, revision)` trước rồi mới cắt top-k. Tách phần lời thoại gần đây để giải đại từ khỏi phần bằng chứng được trích. Khi đổi đối tượng, đầu câu trả lời phải nói lại đối tượng đã chọn. Không cần thêm vector database chỉ để tìm lại một giá trị có ID. Nghiên cứu [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) cho thấy vị trí thông tin trong context dài có thể thay đổi kết quả trên các tác vụ họ thử; [Mem2ActBench](https://aclanthology.org/2026.acl-long.370.pdf) phân biệt tìm lại dữ kiện và áp dụng đúng nó vào tham số hành động.

**Vai trò thực tế của skill.** Trong Study 4, D_on có 60/60 lượt được mời dùng skill nhưng chỉ 5 lượt có đọc; D_off là 23/60. Ở Study 2 là 11/24 ở mỗi nhánh. Số đọc thay đổi theo tác vụ và các công cụ thay thế, không phải một phép thử chứng minh skill giúp hay làm hại. Quy tắc không được nhầm attribution với cơ chế, không được gán sai chủ thể hoặc đọc sai trạng thái phải nằm trong dữ liệu và điều kiện phát hành. Hướng dẫn tùy chọn vẫn hợp lý cho phân tích bất đồng, phản biện hồ sơ và thu hẹp câu hỏi.

### Truy xuất có nguồn chưa chắc đã có bằng chứng

`search_toxicology_evidence` có giới hạn truy xuất, chuẩn hóa, lọc, chống trùng và đánh giá mức liên quan trong trường hợp phù hợp. `get_evidence_record` đọc bản đã lưu, `read_evidence_text` lấy đoạn có vị trí khi provider hỗ trợ. Truy vấn phụ dựng từ tên do server giữ là cải tiến đáng giữ. Trong code đang xem, kế hoạch bổ sung áp dụng cho Europe PMC và từ điển endpoint của nó mới có hERG; không nên suy rộng tính năng này sang Tox21 hay toàn bộ nguồn.

- **Cách ghép kết quả:** Truy vấn của model chạy trước, truy vấn có cấu trúc bổ sung tài liệu chưa có. Trong điều kiện giới hạn số bản ghi được nhận, thứ tự ghép có thể ảnh hưởng tài liệu nào được ưu tiên. Nên đo recall của tài liệu quyết định và passage hỗ trợ, không chỉ số bài trả về.
- **Phạm vi:** Đối với analysis thông thường, `endpoint` trong công cụ tìm có thể vắng; nhánh đánh giá đích danh endpoint khi đó khác nhánh có target. Bản ghi dedup có thể được dùng lại ở mức session. Tách `Document` bất biến khỏi `RelevanceAssessment(question_id, subject_id, endpoint, version)`. Mọi nhận định về dữ liệu trực tiếp phải có kiểm tra đúng phạm vi ở thời điểm sử dụng.
- **Độ sâu đã đọc:** Phân biệt metadata, abstract, đoạn đầy đủ, bảng, tài liệu bị từ chối hoặc không tải được. Chỉ gắn nguồn vào câu được passage tương ứng hỗ trợ. Không coi tiêu đề hay việc tìm ra bài là xác nhận quan điểm.
- **Số nguồn độc lập:** Dùng khóa nguồn gốc để đếm thí nghiệm độc lập. Hai bản ghi lặp lại cùng kết quả không làm bằng chứng mạnh lên. Hiển thị lý do loại hoặc hạ mức đối với kết quả không cùng phạm vi.
- **Hạn chế dữ liệu:** Kho dữ kiện đã có, nguồn công khai và nhà cung cấp LLM là ba kênh khác nhau. Quyền tìm ngoài không đồng nghĩa quyền gửi nội dung cho model, và cấm tìm ngoài không đồng nghĩa đang chạy hoàn toàn nội bộ.

Đây là chỗ nên đo retrieval và generation độc lập như cách tiếp cận của [RAGChecker, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html). [PaperQA2](https://arxiv.org/html/2409.13740) là một ví dụ về tìm, xếp hạng và cô đọng bằng chứng trước khi tổng hợp; nó không phải lý do tự động thay phần tìm kiếm hiện tại bằng một hệ RAG mới.

### Đối chiếu hERG là một năng lực riêng, không phải “điểm độc tính tổng”

Hệ thống đã tách dự đoán, phép đo cùng chủ thể, thông tin ghi nhận, kết quả từ đối tượng tương tự và lý thuyết. Trong `domain/standing.py` chỉ bằng chứng trực tiếp phù hợp mới có quyền quyết định quan hệ với dự đoán theo quy tắc công bố. `defer` không có nghĩa “đảo nhãn”; `undetermined` không có nghĩa tốt hay xấu. Điều chưa biết phải gắn với câu hỏi, phạm vi và tình trạng nguồn.

| Trạng thái cần truyền đạt | Cách viết nên dùng | Tránh |
|---|---|---|
| Có dữ liệu trực tiếp phù hợp, cùng hướng | “Kết quả đo phù hợp với phân loại của mô hình trong phạm vi này.” | “Đã chứng minh an toàn/độc tính.” |
| Có dữ liệu trực tiếp làm dự đoán cần xét lại | “Chưa nên dùng riêng nhãn dự đoán này. Kết quả đo cùng phạm vi cho tín hiệu khác.” | Tự động chuyển sang nhãn đối diện hoặc biến thành quyết định lâm sàng. |
| Có thông tin gián tiếp | “Có thông tin tham khảo, nhưng chưa đủ để kiểm chứng riêng đối tượng này.” | Gộp dữ kiện đối tượng gần giống thành xác nhận trực tiếp. |
| Đã tìm, chưa có dữ liệu phù hợp | “Chưa tìm được phép đo phù hợp trong những nguồn đã kiểm tra.” | “Không có nguy cơ.” |
| Không truy cập được hoặc không được phép tìm | “Nguồn chưa truy cập được” hoặc “Phiên này chỉ dùng dữ liệu nội bộ”. | “Đã tìm và không có bằng chứng.” |

Bộ tiêu chí hợp lý để đánh giá là độ liên quan, độ tin cậy, tính nhất quán và phụ thuộc giữa các dòng bằng chứng. Đây là hướng dẫn phương pháp, không phải tuyên bố ToxAgent đã đạt chuẩn của [EFSA về weight of evidence](https://efsa.onlinelibrary.wiley.com/doi/10.2903/j.efsa.2017.4971) hay [OECD về tổng hợp bằng chứng](https://www.oecd.org/content/dam/oecd/en/publications/reports/2019/10/guiding-principles-and-key-elements-for-establishing-a-weight-of-evidence-for-chemical-assessment_b1dcb84c/69b366a9-en.pdf).

### Giao diện với SMILESGNN và XAI

Điểm giao với kế hoạch predictor nên là một contract có phiên bản. Không cần chờ quá trình nghiên cứu SMILESGNN mới sửa được agent, và cũng không nên thay pipeline huấn luyện trong cùng một thay đổi đánh giá agent.

- **Nhận dạng kết quả:** Đóng băng `analysis_id, subject_id, endpoint, task, served_model_id, artifact_version, threshold, threshold_source, score_kind, calibration_status, applicability_method`. Ưu tiên model thực trả kết quả, không dùng model được yêu cầu nếu khác. `CreateAnalysis._resolved_model` đã có nguyên tắc hữu ích này cho explanation.
- **Ngưỡng:** Ngưỡng phân lớp của predictor khác quy tắc đối chiếu phép đo và khác ngưỡng người dùng kéo để khám phá biểu đồ. Ghi tên, đơn vị, phiên bản và tác động của từng loại. Một thay đổi trên biểu đồ không được thay verdict đã lưu.
- **Trạng thái model:** Endpoint mặc định trong code là hERG và Tox21. Artifact `clintox-smilesgnn-v1` được ghi nhận bị chặn trong hồ sơ của dự án, không được dùng hERG làm thay thế. Model nghiên cứu và model được cấp quyền phục vụ là hai trạng thái khác nhau. Giao diện phải lấy danh mục đang khả dụng ở runtime thay vì hard-code một kết luận từ tài liệu.
- **Độ tin cậy:** Điểm mô hình không phải xác suất rủi ro lâm sàng. Kiểm tra thành phần bằng luật không thay thế đánh giá OOD học được. [OECD QAF, ấn bản 2](https://www.oecd.org/content/dam/oecd/en/publications/reports/2024/11/q-sar-assessment-framework-guidance-for-the-regulatory-assessment-of-quantitative-structure-activity-relationship-models-and-predictions-second-edition_cc89955e/bbdac345-en.pdf) tách chất lượng model khỏi việc một dự đoán cụ thể có phù hợp với mục đích sử dụng hay không.
- **Giải thích:** Gắn `model_id × endpoint × task × explainer_method × validation_version`. Với phần `grad_x_input_v2` được ghi trong model card, phép kiểm đã báo cáo 15/34 và 14/35 lượt thắng so với đối chứng ngẫu nhiên ở hai cấu hình đã đo. Không đủ để gọi vùng tô màu là cơ chế hay bằng chứng độc lập; kết quả chưa đo phải ghi “chưa đánh giá”, không mượn trạng thái của model khác. [Sanity Checks for Saliency Maps](https://proceedings.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf) là tiền lệ phương pháp về giới hạn của kiểm tra bằng mắt trên ảnh, không phải bằng chứng thực nghiệm cho ToxAgent.

Với mỗi biến thể SMILESGNN mới, điều kiện tích hợp tối thiểu là fixture dự đoán bất biến, manifest đầy đủ, trạng thái endpoint và trạng thái kiểm thử giải thích. Chạy cùng fixture qua lookup, hội thoại, biểu đồ, hồ sơ và báo cáo; mọi giá trị xuất hiện phải trỏ về đúng phiên bản model đã tạo ra nó. Các số về XAI ở đây lấy từ `docs/reference/model-card.md` và `docs/reference/capability-matrix.md:30-35` cho `herg-tox21-chemberta-v1`, không chuyển chúng sang SMILESGNN. Với model đồ thị mới, có thể xem thêm các trục độ chính xác, ổn định, trung thực và nhất quán của [Evaluating Attribution for Graph Neural Networks, NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/file/417fbbf2e9d5a28a855a11894b2e795a-Paper.pdf).

## Hiệu năng và chi phí: đo chỗ lặp trước khi đổi model

### Hỏi nhẹ vẫn mang theo một bộ hợp đồng lớn

Dùng `build_registry` với provider giả hỗ trợ full text và đủ capability; đo `registry.descriptors` bằng `harness.prompt_budget.estimate_tokens`. Số dưới đây chỉ là schema và mô tả công cụ, chưa tính system prompt, câu hỏi, lịch sử hay kết quả tool. Cấu hình thiếu provider có thể cấp ít tool hơn.

| Profile | Số tool | Schema ước tính | Phần đáng chú ý |
|---|---:|---:|---|
| `decision_support` | 24 | 18.136 | Nộp answer 4.449; cập nhật case 3.269; lập bước 1.426. |
| `decision_support_read` | 13 | 8.229 | Nộp answer đã chiếm khoảng 54,1% schema. |
| `decision_support_repair` | 4 | 5.793 | Nộp answer chiếm khoảng 76,8%. |
| `claim_review` | 1 | 344 | Chi phí lớn nằm trong gói bằng chứng chứ không phải tool. |
| `report_synthesis` | 1 | 1.762 | Có một biên nhận dữ liệu rõ ràng cho công đoạn tổng hợp. |

Bỏ vài tool nhỏ không giải quyết được giá của câu hỏi “Điểm bao nhiêu?”. Chỉ riêng việc cho model biết cách nộp một câu trả lời tổng quát đã vượt mục tiêu mềm 2.500 token của profile đầy đủ. `PROMPT_TARGETS` không phải giới hạn cứng, và chưa có target riêng cho mọi profile thực chạy. Không biến 2.500 thành lệnh cắt chuỗi vì có thể cắt mất phạm vi hoặc căn cứ.

Trong Study 4 D_on, manifest lượt investigator có trung vị 23.056 token ước tính; trung vị tỷ lệ schema trong từng prompt là 78,66%. Trong phase `investigator` và `hard_correction`, một run thực dùng trung vị 8 tên tool khác nhau, P95 là 9, cả 60 run mới dùng 17 tên. Có 59/60 lượt gọi `get_artifact_inventory` đầu tiên. Đó là ứng viên để nạp sẵn danh mục tối thiểu rồi đo số vòng gọi tiết kiệm được. Không xóa các tool còn lại chỉ vì bộ hERG này không dùng tới.

Hai thay đổi nên đi cùng nhau: không nạp schema tổng quát vào lookup, và chỉ cho phép nhóm tool đúng với đối tượng, nguồn có thể dùng và giai đoạn. [Tài liệu toolset của Pydantic AI](https://ai.pydantic.dev/toolsets/) mô tả cơ chế lọc theo ngữ cảnh; [hướng dẫn context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) giải thích lợi ích của giữ tham chiếu nhẹ rồi tải chi tiết đúng lúc. Cần đối chiếu API với bản pin `pydantic-ai-slim==2.83.0` trước khi triển khai, không nâng phụ thuộc chỉ để thử ý tưởng này.

### Phát hiện quan trọng ở reviewer

Reviewer nhận một danh sách claim, mỗi claim có nguồn liên quan. Khi nhiều claim cùng trỏ tới một observation đối chiếu, `_what_it_was_made_of` lặp lại toàn bộ `_standing_bundle`, gồm quy tắc, các tầng, thông tin hỗ trợ và giới hạn. Một gói có thể chứa cùng nội dung hàng chục lần. Trong 63 lần đối chiếu của Study 4 D_on, có 1.130 mục phải review. Khối standing xuất hiện 1.058 lần nhưng chỉ cần 63 khối riêng nếu mỗi prompt giữ đúng một bản cho mỗi nội dung đồng nhất trong prompt ấy.

Phép thử mới dựng lại từng gói từ đúng answer và dữ liệu gốc bằng `claim_review.review_bundle`. Chỉ thay những khối JSON giống hệt bằng `standing_ref` và một bảng `standing_by_ref` cục bộ, thêm chỉ dẫn tra bảng, giữ từng trường, trích đoạn, phạm vi và quy tắc. Ở cả 63/63 lượt, số ký tự, token ước tính và dấu vân tay của từng thành phần prompt gốc đều khớp runtime manifest. Giải tham chiếu gói rút gọn cho JSON bằng bản gốc 63/63 lần. Phép đo này ở lớp chuẩn bị prompt của harness, không kiểm tra byte của gói tin thực gửi cho nhà cung cấp.

| Lượt review | n | Trung vị trước | Trung vị thử nghiệm | P95 trước | P95 thử nghiệm | Giảm trên tổng ước tính |
|---|---:|---:|---:|---:|---:|---:|
| Lần đầu | 46 | 27.015 | 6.949 | 37.743 | 8.175 | 74,99% |
| Sau sửa | 17 | 31.542 | 7.461 | 41.040 | 8.839 | 76,13% |
| Cả hai | 63 | 27.935 | 7.068 | 40.169 | 8.175 | **75,33%** |

Tổng ước tính trên 63 prompt giảm từ 1.773.708 xuống 437.540 token. Đây là phép đo đầu vào tại thời điểm khởi tạo từng lượt reviewer, không phải số token thực trả phí hay toàn chuỗi model call. Khôi phục dữ liệu không chứng minh model sử dụng bảng tham chiếu tốt như đọc bản lặp. Trước khi bật, cần chấm mù trên cùng candidate và xác minh mức bỏ lọt claim thiếu căn cứ, nhất là câu có nhiều nguồn, không tăng.

Nhiều mục được xếp vào loại `derived_numeric` đang đi qua reviewer. Có 804 lượt kiểm loại này ở nhánh bật đối chiếu khi tính cả vòng hai; không phải 804 phép tính số khác nhau. `plan_checks` chuyển observation loại `calculation` không có method được đăng ký tính lại sang review, bao gồm nhiều trạng thái của standing. Chỉ nên chuyển phần **đối chiếu chính xác trường dữ liệu và câu mẫu do server tạo** sang kiểm bằng code. Nội dung người viết tự gán thêm phạm vi hoặc hệ quả vẫn phải được xét ngữ nghĩa.

Điểm kiểm tra: `application/investigation/claim_review.py:50-157,178-179,223-264`, `claim_verification.py:158-246` và `harness/gateway/release.py:269-315`. Không cần nén hay tóm tắt lại bằng một model khác. Phép thay ở đây là thay đổi cấu trúc mất mát bằng không ở mức dữ liệu.

### Sửa cục bộ có giá trị, nhưng lý do không phải bản sửa thường xuyên phá claim

17/60 lượt D_on đi qua sửa ngữ nghĩa; 10 cuối cùng được công bố sau sửa và 7 chỉ còn dữ kiện. Có 13/17 lượt chỉ bị chặn đúng một claim ở vòng đầu. Tổng cộng 25/391 claim ban đầu của nhóm sửa bị chặn. So theo `local_ref`, 366 claim không bị chặn có 0 bị loại và 1 đổi text. Điều này không chứng minh các nguồn và tham chiếu đều bất biến, nhưng bác bỏ cách nói rằng model hiện thường xuyên viết hỏng toàn bộ phần còn lại.

Nên dùng patch để giảm khối lượng sinh lại và giảm phạm vi phải xét lại, không vì cho rằng cơ chế sửa hiện tại vô dụng. Một patch phải nhắm đúng `base_revision` và `local_ref`, giữ căn cứ hoặc nêu rõ lý do thay căn cứ. Server áp patch, tính lại các phần phụ thuộc, chạy lại toàn bộ kiểm tra cấu trúc. Chỉ giữ kết quả review cũ khi nội dung, bằng chứng, phạm vi và quy tắc đều không đổi; nếu không chắc, review lại toàn bộ.

### Hợp đồng sinh câu trả lời đang làm khó chính model

Trong 60 lượt D_on, 43 bản nộp đầu bị từ chối. Những mã xuất hiện trong ít nhất một lần từ chối của mỗi run gồm `evidence_span_not_read` ở 18 run, `answer_placeholder_unknown` ở 14, `claim_has_no_basis` ở 7, `unclaimed_numeric_value` ở 6. Các nhóm có thể trùng. Riêng trong 14 lượt rơi vào fallback, 8 đã gặp placeholder không tồn tại và 5 đã gặp lỗi đoạn chưa đọc.

| Lỗi | Thu nhỏ không gian model có thể chọn sai | Rào chắn cần giữ |
|---|---|---|
| Đoạn chưa đọc | Sau khi đọc thành công, trả về danh sách `passage_ref` của các đoạn đã mở. Một claim chọn ref thay vì tự chép locator. | Server vẫn xác nhận đúng tài liệu, đúng đoạn và quyền dùng trong run. |
| Placeholder không tồn tại | Dùng nút tham chiếu hoặc các block có danh sách fact đã được cấp. Không yêu cầu model vừa tự đặt ID vừa lặp lại chúng trong Markdown dài. | Bất kỳ ref mồ côi nào cũng phải bị chặn. |
| Không có căn cứ | Cung cấp fact có `observation_id, field_path, scope, limitations` ngay khi đọc. Phân biệt mô tả dữ kiện và nhận định có bằng chứng. | Không tự gắn một bài bất kỳ sau khi model đã viết xong. |
| Số không thuộc claim | Tạo số hiển thị, tỷ lệ và ngưỡng bằng một formatter theo locale, phân biệt số với tên endpoint và mã tài liệu. | Không nới việc kiểm số chỉ để tăng tỷ lệ phát hành. |
| Thiếu giới hạn | Derive giới hạn bắt buộc từ nguồn và kiểu nội dung; model chỉ giải thích giới hạn cụ thể. | Khi xuất bản phải giữ cả mã và chi tiết có ý nghĩa với ca hiện tại. |

### Thời gian chờ thực tế trên vết chạy cũ

| Study 4, n = 60 mỗi nhánh | Q_bare | D_off | D_on |
|---|---:|---:|---:|
| Thời gian `records.seconds`, trung vị / P95, giây | 17,55 / 65,90 | 48,70 / 100,00 | 111,30 / 245,50 |
| Số lượt usage model, trung vị / P95 | Không cùng cách ghi | 11 / 19 | 12 / 18 |
| Số lần gọi tool, trung vị / P95 | Không có | 11 / 16 | 12 / 16 |
| Độ dài chỉ những narrative sản phẩm phát hành, trung vị / P95 | Không áp dụng | 333 / 495 | 595 / 730 |

Độ dài tính bằng tách theo khoảng trắng trên văn bản benchmark tiếng Anh, không phải số từ tiếng Việt hay độ dài toàn trang. D_on có trung vị chỉ hơn một lần gọi model và một tool so với D_off, nhưng trung vị thời gian cao hơn 62,6 giây. Không thể gán hết chênh lệch đó cho một cuộc gọi vì trình tự công việc, review, độ dài, cache và dịch vụ ngoài đều thay đổi.

- **Dữ liệu có trước lời giải:** Từ `runs.started_at` đến standing đầu tiên là 24,35 giây ở trung vị; đến bản cuối là 42,75 giây. Từ bản đầu đến kết thúc là 79,11 giây; từ bản cuối đến kết thúc là 54,41 giây, với 28/60 lượt còn ít nhất 60 giây. Đây là các phân vị riêng, không lấy hiệu hai trung vị để thay trung vị của hiệu.
- **Biến động phiên bản:** 30/60 lượt có hai observation standing. Trong 2/30, verdict đầu và cuối khác nhau. Không phát luôn một kết luận tạm mà không có phiên bản và cơ chế thay thế. Trong 39 narrative không thấy trường hợp hình chọn nhầm bản cũ theo chính sách hiện tại.
- **Cache đề xuất:** Tổng thời gian các lần gọi standing trong một run có trung vị 30,2 giây, P95 124,8 giây. Trong 30 lượt gọi lại, 23 có ít nhất một nguồn không khả dụng ở lần đầu. `standing._reuse` trả về không dùng lại toàn bộ cụm nếu một nguồn chưa sẵn sàng. Nên giữ receipt thành công riêng từng provider, chỉ thử lại phần thiếu khi có lý do. Không suy ra 23 cuộc gọi chắc chắn thừa.
- **Đo đúng cache:** 60 prompt investigator có 60 prefix hash khác nhau dù trung vị phần được gắn nhãn có thể cache là 99,215%. `split_system_prompt` tính cả phần case động đứng trước mốc “Pinned references” vào prefix. Đây là cảnh báo về phép đo, không chứng minh provider không có cache hit. Tách hash của chỉ dẫn tĩnh, schema, task và bằng chứng; kiểm tra các hàng cache-read thực.
- **Lượng thông tin khi chờ:** Trung vị 121,5 event/run D_on, trong đó 38,5 event loại reasoning. Đó là lượng event mà backend lưu, không phải số dòng UI vì có gộp. Tiến độ cho người dùng không nên là bản chuyển tiếp nguyên log.

## Agent có làm người dùng quyết định tốt hơn không?

### Cần đọc đồng thời độ đúng, độ bao phủ và lý do không kết luận

Trong Study 4, mỗi nhánh nhận cùng 60 ca hERG đã biết, chọn sẵn 30 dự đoán sai và 30 đúng. Chỉ một backbone và một lần thử mỗi ca mỗi nhánh. Kết quả phân loại được đọc từ dòng `Call:` theo đúng protocol, không đoán lại từ văn xuôi. Model đơn có hai dòng không có đầu ra sử dụng được; chúng vẫn ở mẫu số.

| Chỉ tiêu | Predictor gốc | Q_bare | D_off | D_on |
|---|---:|---:|---:|---:|
| Sửa được / 30 ca ban đầu sai | 0 | 14 | 1 | 6 |
| Làm sai / 30 ca ban đầu đúng | 0 | 6 | 0 | 0 |
| Giữ đúng / 30 ca ban đầu đúng | 30 | 23 | 23 | 17 |
| Chốt nhãn / 60 | 60 | 58 | 45 | 31 |
| Đúng trong nhóm chốt | 30/60 | 37/58 | 24/45 | 23/31 |
| Sai trong nhóm chốt | 30 | 21 | 21 | 8 |
| Không có nhãn kết luận | 0 | 2 | 15 | 29 |
| Kết quả đúng trên tất cả yêu cầu | 50,0% | 61,7% | 40,0% | 38,3% |

D_on đúng 74,2% trong số đã chốt nhưng chỉ chốt 51,7% số ca. “Không làm hỏng dự đoán đúng nào” không có nghĩa giữ được 30/30: chỉ có 17/30 được giữ dưới dạng kết luận đúng, 13 còn lại không có kết luận nhị phân. Mức tăng số ca sửa được từ 1 lên 6 so với D_off có kiểm định McNemar chính xác hai phía p = 0,125. Không đủ cơ sở kết luận agent hơn đối chứng hoặc sẽ tốt trên chất chưa từng được đo.

### Tách thất bại sản phẩm khỏi việc chủ động không trả lời

```text
60 run D_on hoàn thành về mặt thực thi
  14 fallback do không nộp được draft hợp lệ
   7 chỉ còn dữ kiện sau đối chiếu ngữ nghĩa
  39 có narrative được phát hành
       5 trả lời không thể phân định
       3 thiếu dòng Call: mà benchmark cần
      31 chốt nhãn
          23 đúng theo nhãn bộ dữ liệu
           8 không đúng
```

Không nên quảng bá cả 29 lần không có nhãn như năng lực từ chối thông minh. Chỉ 5 câu thể hiện rõ `cannot_tell` theo định dạng bài thử; cũng chưa có chuyên gia xác nhận cả 5 đều từ chối đúng. Ba câu thiếu dòng `Call:` là lỗi tuân thủ format theo thước đo này, không nhất thiết là ba câu vô dụng cho người đọc.

Ở 14 dự đoán sai mà công cụ độc lập gắn `defer`, 6 thành câu chốt đúng, 2 trả lời chưa thể xác định, 4 fallback và 2 chỉ còn dữ kiện. Đối với người nghiên cứu, một cảnh báo có căn cứ cần dừng tin vào nhãn gốc đã có giá trị dù chưa thể đổi nhãn. Vì vậy phải đo riêng **tỷ lệ cảnh báo đúng đến được người dùng** và **tỷ lệ thay nhãn đúng**, không buộc một việc thay cho việc kia.

### Tám câu chốt sai tập trung ở đâu?

Phân nhóm hậu nghiệm theo verdict cuối của D_on, rồi xem cả ba nhánh trên đúng các case đó. Các ô ba số theo thứ tự **đúng / sai / không chốt**. Hai nhánh đối chứng không được nhìn thấy verdict này khi chạy.

| Nhóm bằng chứng | n | Predictor vốn đúng / sai | D_on | D_off | Q_bare |
|---|---:|---:|---:|---:|---:|
| Đồng thuận `corroborated` | 17 | 17 / 0 | 11 / 0 / 6 | 13 / 0 / 4 | 14 / 2 / 1 |
| Cần xem lại `defer` | 14 | 0 / 14 | 6 / 0 / 8 | 1 / 9 / 4 | 6 / 8 / 0 |
| Chưa phân định `undetermined` | 29 | 13 / 16 | **6 / 8 / 15** | 10 / 12 / 7 | 17 / 11 / 1 |

**Cả 8 câu chốt sai của D_on đều ở nhóm chưa phân định.** Trong 31 ca có tín hiệu đồng thuận hoặc cần xét lại, D_on có 17 câu chốt đúng, 14 ca không chốt và chưa quan sát câu chốt sai. Ngược lại, ở nhóm chưa phân định chỉ 6/14 câu chốt đúng. Đây là cơ sở để tập trung kiểm tra chất lượng lập luận khi thiếu bằng chứng trực tiếp, thay vì yêu cầu mọi lượt viết thêm giải thích.

Nếu hồi cứu chỉ giữ các câu D_on đã chốt ở hai nhóm phân định được thì còn 17/60 câu, đều khớp nhãn tập dữ liệu. Đây không phải mô hình đạt 100% accuracy: ta đã bỏ 43 ca và chọn quy tắc sau khi xem kết quả. Nguồn phép đo còn có thể chung gốc với nhãn. Không dùng kết quả này để tự động đảo nhãn khi `defer` hoặc mặc định chặn toàn bộ `undetermined`.

Một phép thử hữu ích hơn cho vòng tiếp theo là so ba cách trên cùng dữ kiện: thẻ kiểm tra do server dựng, thẻ cộng lời giải thích đã duyệt, và giao diện hiện hành. Câu hỏi nghiên cứu là khi nào lời giải thích của model thay đổi đúng quyết định người đọc so với chỉ xem thẻ bằng chứng. Nếu không có nhánh chỉ dùng code, rất khó quy công đúng cho agent.

### Vì sao banner xanh chưa đủ?

Trong 39 narrative D_on, `knowledge_outcome` có 21 `evidence_insufficient`, 10 `answered_from_artifacts`, 3 `needs_user_input`, 3 `supported_assessment` và 2 `none`. Có 23 lượt model khai `sufficient` nhưng server suy ra `insufficient_evidence`, 11 lượt khác server phân loại là trả lời bằng artifact. Chưa thể coi tất cả là lỗi: phân loại nguồn hỗ trợ và việc hoàn tất câu hỏi cụ thể là hai trục khác nhau. Nhưng cần kiểm tra từng lệch nghĩa trước khi dùng status làm nhãn huấn luyện hoặc thước đo thành công.

Trong 18 câu đã chốt nhưng mang trạng thái `evidence_insufficient`, 15 câu khớp gold và 3 sai. Trong 8 câu chốt từ `answered_from_artifacts`, 3 đúng và 5 sai. Chặn máy móc nhóm thứ nhất sẽ mất 15 câu đúng nhưng vẫn lọt 5 câu sai. Nhãn về mức đủ của bằng chứng không phải xác suất câu trả lời đúng, và nhắc lại dự đoán chính xác về mặt dữ liệu vẫn có thể là câu trả lời sai về thực nghiệm.

`domain/decision_state.finalize` chủ yếu xét propositions, nguồn và điều kiện kết thúc; `domain/run_result.knowledge_outcome_of` còn xét việc có công bố. `ReleaseBanner` lại mô tả trạng thái kiểm tra nguồn. Cần trình bày hai câu riêng: “Đã kiểm tra cách trích dẫn” và “Chưa đủ dữ kiện để kết luận về câu hỏi này”, nếu cả hai cùng đúng. Không nhất thiết chặn mọi câu có bất định; thay vào đó kiểm tra nhận định có vượt quá mức bằng chứng cho phép không.

### Một phép tính để đội quyết định mục tiêu

Giả sử một nhãn sai gây tổn thất 1 đơn vị; chủ động trả lời chưa đủ căn cứ gây tổn thất `u`; không xuất được nhãn do fallback, chỉ còn dữ kiện hoặc lỗi format gây tổn thất `v`. Gộp ba kiểu sau chỉ nhằm minh họa; sản phẩm thật nên ước lượng mỗi kiểu riêng. Không tính thời gian, mức độ nghiêm trọng của từng lỗi hay giá trị của lời giải thích.

```text
L(Q_bare) = 21 + 2v
L(D_off)  = 21 + 15v
L(D_on)   =  8 + 5u + 24v
```

Trên đúng 60 ca này, D_on có tổn thất thấp hơn Q_bare khi `5u + 22v < 13`. Nếu coi mọi lần không kết luận có chi phí ngang nhau, điểm đổi thứ tự là `13/27 ≈ 0,4815` lần chi phí một câu sai. Không có lý do áp con số đó làm ngưỡng sản phẩm; mẫu đã được cân bằng theo lỗi predictor, không theo thực tế sử dụng. Giá trị của phép tính là chỉ ra câu hỏi cần hỏi nhóm chuyên môn: khi nào một cảnh báo có ích đáng giá hơn một nhãn dứt khoát?

Cách nhìn này kế thừa tinh thần đánh đổi rủi ro và độ bao phủ của [Selective Classification](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), cũng như việc đưa chi phí và không kết luận vào cùng mục tiêu trong [Cascaded Language Models for Cost-Effective Human–AI Decision-Making](https://proceedings.neurips.cc/paper_files/paper/2025/file/10e0c427408ccc6e073d9464e2280f89-Paper-Conference.pdf). Các biểu thức trên là phân tích độ nhạy tính riêng cho ToxAgent, không phải công thức được hai bài đó kiểm định trên dữ liệu của dự án.

### Các nghiên cứu còn lại xác nhận được gì?

Đã đối chiếu với `docs/research/ladder-benchmark-protocol.md`, `docs/results/ladder-benchmark-2026-12-24.md` (phần Round 2, Study 3 extension và Study 4) và `docs/research/ladder-study2-case-clustered-intervals-2026-12-27.md`. Số điểm theo rubric của Study 2 và F1 của Study 3 dưới đây trích từ kết quả nghiên cứu trong repo, không phải lần chấm chuyên gia mới. Sổ tái lập chủ yếu kiểm tra trace Study 2 và tính lại kết quả Study 4.

- **Study 1:** Đánh giá một công cụ quy tắc trên dữ liệu có phép đo, không đánh giá chất lượng viết hay hành vi agent. Khi nhãn và kho đối chiếu có chung nguồn gốc, tính độc lập với model không đồng nghĩa độc lập với gold benchmark.
- **Study 2:** Trên 6 ca lỗi, 3 lần lặp, tỷ lệ chạm đúng điểm phân biệt là 7/18 D_on, 4/18 D_off, 6/18 Q_bare. Chênh D_on với D_off khoảng +16,7 điểm phần trăm, nhưng hiệu ứng tập trung ở hai ca. Kiểm định dấu theo ca cho p = 0,50, không dùng p = 0,25 theo từng cặp trial như số cũ. Khoảng bootstrap cụm 0 đến 0,39 còn chạm 0. Sáu cụm là quá ít để kết luận vững.
- **Study 3:** Ở 50 câu đầu với abstract thích hợp sẵn trong tập truy xuất, label-only F1 sản phẩm 0,742, model đơn 0,825. Chênh lệch −0,083, khoảng −0,216 đến +0,044. Không thể kết luận sản phẩm kém hơn chắc chắn, cũng không được coi label-only là chất lượng truy xuất, trích đoạn hay chất lượng UX. [SciFact gốc](https://aclanthology.org/2020.emnlp-main.609/) còn quan tâm đến bằng chứng và đoạn lý giải.
- **Sai lệch phép đo:** `evals/ladder/study2.shown_answer` lấy Markdown từ answer công khai hoặc ghép `fact.text` khi chỉ còn dữ kiện. Nó không tái tạo banner, nội dung chip, hình, dossier và giá trị mà message thực ghép thêm. 7/7 thông điệp facts-only D_on ở Study 4 khác chuỗi benchmark theo phép so text. Đây là lý do thêm một bài đo tại lớp hiển thị, không phải lý do sửa hồi tố điểm của protocol cũ.

Đối với thử nghiệm lặp, lấy case làm đơn vị resample, giữ các lượt cùng case đi cùng nhau. Nghiên cứu về [cluster bootstrap cho dữ liệu phân cấp](https://pmc.ncbi.nlm.nih.gov/articles/PMC7148287/) cũng nêu giới hạn của việc resample khi số cụm nhỏ. Báo cáo cần ghi riêng model, phiên bản công cụ, prompt, policy, timeout và nguồn truy xuất; nghiên cứu [Harness Sensitivity Audit](https://arxiv.org/abs/2612.06911) là một preprint liên quan, không thay bằng chứng đối chứng của chính dự án.

## Kiến trúc đích

### Tách việc cần suy luận khỏi việc chỉ cần đọc đúng trường

Hệ thống cần một nơi quyết định nhiệm vụ, một nơi quyết định phần được công bố và nhiều cách trình bày phù hợp với từng màn hình. “Một nơi” là một hàm hoặc module có chủ sở hữu và test, không phải một microservice. Nên giữ `Pydantic AI` cho vòng điều tra trong ADR 0015. Vấn đề đã đo xuất hiện ở cả hai phía của vòng agent: trước khi model biết phải trả lời gì và sau khi model đã xong.

| Phương án | Khi có ích | Quyết định cho ToxAgent |
|---|---|---|
| Chỉnh prompt trên kiến trúc hiện tại | Câu văn dài, cách chọn ví dụ, lỗi định dạng cục bộ. | Làm sau khi sửa luồng dữ liệu. Prompt không ngăn được React gắn sai trường hoặc SSE phát preview. |
| Investigator đơn, workflow do code sở hữu và reviewer có điều kiện | Cùng một đối tượng, cần duy trì đúng phiên bản và quyền công bố qua nhiều bước. | **Phương án mặc định.** Tận dụng registry, policy, SQL, checkpoint và các bộ test đang có. |
| Nhiều agent chuyên môn làm song song | Hai nhiệm vụ thực sự độc lập, có dữ liệu đầu vào và tiêu chí hoàn thành riêng. | Chưa có căn cứ thay cả hệ thống. Nếu thử, chỉ tách nhánh đọc có thể chấm độc lập, không cho hai tác nhân cùng ghi hồ sơ. |
| Chuyển sang graph runtime | Khi cần dừng để chuyên gia duyệt lâu, resume qua nhiều worker, chuyển phiên bản graph đang chạy hoặc rẽ nhánh dài hạn. | Chỉ làm thử nghiệm hẹp nếu cơ chế checkpoint và lease hiện có không đáp ứng. Phải chứng minh khôi phục tốt hơn mà không có hai kho trạng thái cạnh tranh. |
| Thay backbone hoặc thêm “hội đồng phản biện” | Sai lầm còn lại do năng lực hiểu nguồn, không phải do chọn nguồn, chuyển trường hay giao diện. | Giữ một backbone cố định để đo tác dụng từng bản sửa. Sau đó thử chéo model trên tập tranh chấp giống hệt. |

Nghiên cứu [MAST, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b1041e52d3be19f0a9bc491657488e4a-Abstract-Datasets_and_Benchmarks_Track.html) phân biệt lỗi thiết kế, lệch phối hợp giữa agent và kiểm chứng nhiệm vụ. [Kim và cộng sự](https://arxiv.org/html/2512.08296v1) và [phần tổng kết của Google Research](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/) tìm thấy tác dụng phụ thuộc khả năng tách nhỏ công việc trong các thử nghiệm của họ. Đây là lý do cần thử có đối chứng, không phải định luật cấm dùng nhiều agent ở độc chất học.

```text
Câu hỏi + lựa chọn hiển thị + quyền + phiên bản
    |
    v
TurnSpec                         [tính một lần, lưu lý do và phiên bản]
    |-- thiếu đầu vào bắt buộc -> hỏi đúng một điều
    |-- lookup                 -> đọc snapshot bằng code
    |-- explain                -> fact đã đóng phạm vi + mẫu hoặc model giới hạn
    |-- investigate/update     -> investigator + công cụ được cấp ở giai đoạn này
    |-- compare                -> nhiều bản đọc, một phép so sánh cùng tiêu chí
    +-- report                 -> workflow báo cáo có checkpoint
              |
              v
     Fact và PassageRef  +  nhật ký nguồn và giới hạn
              |
        +-----+--------------------+
        |                          |
        v                          v
  Thẻ dữ kiện do code       Claim và diễn giải đề xuất
  kiểm tra và định dạng       -> kiểm cứng -> review -> sửa có giới hạn
        |                          |
        +-----------+--------------+
                    v
     Quy tắc phát hành trên cùng snapshot
                    |
                    v
     PublicResult + AnswerDocument
       |-- chat, thẻ nguồn, Điều tra
       |-- bản tóm tắt, hình và bảng dữ liệu
       |-- báo cáo, in phiên, sao chép
       +-- bộ chấm đúng phần đã trình bày

Nhánh riêng: event nội bộ -> phép chiếu tiến độ -> SSE và events:list
             không có đường từ draft thẳng ra người đọc.
```

### Hợp đồng đầu vào: TurnSpec

Phác thảo sau thu hẹp `GoalContractV1` và thông tin binding hiện có thành một kế hoạch chung cho admission, registry và kiểm tra đầu ra. Đây là kiểu logic, không buộc thêm bảng SQL. Phần ứng viên do model gợi ý không được tự cấp quyền; quyền cuối do server giao từ chính sách hệ thống, cài đặt phiên và yêu cầu hẹp hơn của người dùng.

```text
TurnSpec {
  task: lookup | explain | investigate | update | compare | report | clarify
  scope: concept | analysis | screening | explicit_selection
  bindings: [{subject_ref, snapshot_ref, revision, served_model_ref?}]
  requested: [{question_id, endpoint?, assay?, field?, required_kind, depends_on[]}]
  comparison: none | score_vs_threshold | prediction_vs_evidence |
              subject_vs_subject | before_vs_after
  sources: {stored, external: forbidden | allowed | required, named_providers[]}
  model_access: forbidden | approved_provider
  locale, output_depth, budget_ref, policy_ref, route_reason_codes[]
}
```

- **Nguồn và quyền:** `required` diễn tả nhu cầu, không tự cấp quyền. “Không tìm thêm” đặt `external=forbidden` kể cả khi model muốn tìm; “chỉ dùng nội bộ” có thể còn cấm chuyển dữ liệu sang LLM từ xa. Nếu quyền không đáp ứng được, trả phần đã biết và lý do phần còn thiếu, không ngầm đổi sang nguồn khác.
- **Đối tượng:** Câu hỏi khái niệm không đòi snapshot. Câu hỏi về điểm của “mẫu vừa rồi” dùng lựa chọn đang hiển thị nếu duy nhất; chỉ xin chọn khi thật sự có nhiều cách hiểu dẫn đến kết quả khác. Gắn tập so sánh tường minh, không tự thêm mọi mẫu trong 50 phân tích gần nhất.
- **Nhiều ý:** Với “Cho điểm hERG, ngưỡng và cho biết đã có bài nào phản bác chưa”, sinh ba nghĩa vụ. Hai trường đầu có thể hoàn thành ngay; ý thứ ba có quyền chờ hoặc nhận kết quả chưa tra được. Không dùng một status chung để xóa hai câu trả lời hợp lệ.
- **Định tuyến:** Dùng quy tắc rõ cho ID, endpoint, tiêu chí so sánh, câu hỏi số và phủ định. Phần mơ hồ có thể qua bộ phân loại có schema nếu được phép, ghi lý do và kiểm định với nhãn độc lập. Chỉ hỏi lại nếu các cách hiểu làm đổi subject, phạm vi, quyền hoặc ý nghĩa kết luận. Không biến model router thành khoản phí bắt buộc của mọi lượt.
- **Tách chi phí:** Đặt quyết định lookup hoặc hỏi rõ trước `reserve_agent_run` nhưng sau kiểm quyền, tính hợp lệ, chống gửi trùng, binding và kiểm tra quota phù hợp. Vẫn tạo dấu vết truy nguyên nhẹ cho việc đọc. Câu hỏi đơn giản không nên hết hạn mức LLM chỉ vì nó đến từ ô chat.

Ví dụ: “Cho tôi ngưỡng và nhãn NR-AR của Tox21, không tìm thêm” tạo hai yêu cầu `field` với cùng `assay=NR-AR`, một snapshot, không so đối tượng và cấm tìm mới. Nếu snapshot chỉ có hERG, trả “Lần phân tích này chưa có NR-AR”, không lấy nhãn hERG, không gọi model để đoán và không tự thực hiện phân tích mới.

### Công cụ, bộ nhớ và quyền ghi

Có thể làm các hàm sau thành adapter phía server trên registry sẵn có. Không đề nghị đăng ký thêm tất cả với investigator. Mục tiêu là làm cho việc dùng đúng nguồn đơn giản hơn việc tự viết locator và ID.

```python
def read_facts(scope: BoundScope, fields: tuple[FieldRef, ...]) -> FactBatch:
    """Trả từng trường, phiên bản, giới hạn và lý do thiếu. Không gọi LLM."""

def acquire(intent: EvidenceNeed, scope: BoundScope, limits: Budget) -> Receipt:
    """Chỉ dùng nguồn được phép, ghi kết quả của từng nguồn kể cả khi không đọc được."""

def open_passages(receipt: ReceiptRef, requested: tuple[Locator, ...]) -> PassageBatch:
    """Cấp ref cho đoạn đã thật sự đọc, kèm tài liệu và phạm vi áp dụng."""

def propose_claims(turn: TurnRef, blocks: tuple[ProposedBlock, ...]) -> CandidateRef:
    """Gắn từng nhận định với question_id và fact hoặc passage có trong lượt."""

def review_selected(candidate: CandidateRef, refs: tuple[ClaimRef, ...]) -> Review:
    """Kiểm tra căn cứ còn cần hiểu ngữ nghĩa; không tự tìm nguồn hoặc đổi claim."""

def publish(turn: TurnRef, revision: Revision, decision: ReleaseDecision) -> PublicResult:
    """Kiểm tra phiên bản và công bố đúng một tập dữ kiện, nhận định, giới hạn và nguồn."""
```

Ở đường đọc, chỉ cần resolver và renderer. Ở đường giải thích, chỉ mở nhóm đọc artifact hoặc nguồn đã nhận theo yêu cầu. Ở đường điều tra, mở công cụ phù hợp theo năng lực của subject, sau đó thu hẹp khi chuyển sang review và sửa. Điều kiện này phải đúng ở cả schema mà model nhìn thấy và code thực thi, kể cả khi phát lại lời gọi cũ.

Không cần tạo thêm agent cho công việc có thể chạy đồng thời bằng code. `tools/definitions/standing.py:506-528` **đã** dùng `asyncio.gather` cho hai nhánh nguồn, nên “song song hóa ChEMBL và openFDA” không phải đề xuất mới. Hãy đo từng nhánh, tái sử dụng kết quả đúng phạm vi và tránh gọi lại phần đã thành công. Chỉ chạy song song các thao tác đọc độc lập; gom kết quả về một bước duy nhất để cập nhật revision của case.

### Hợp đồng đầu ra: công bố một lần, trình bày nhiều cách

`RunResultV1` hiện đã tách các trục execution, knowledge, review và disposition. Không cần tạo máy trạng thái thứ hai. `PublicResult` là phép chiếu có phiên bản từ các đối tượng hiện có. `AnswerDocument` là cấu trúc văn bản đã phân giải ref, không phải một câu trả lời khác do model viết lại.

```text
PublicResult {
  release_snapshot_id, subject_ref, analysis_ref?, case_revision, policy_version
  execution, knowledge, review, disposition
  answers: [{question_id, resolution, public_fact_ids[], public_claim_ids[], missing[]}]
  evidence_state: {check_ref?, verdict?, mode?, scope, provider_receipts[]}
  facts: [{id, source_ref, field_path, value, unit?, transform, qualifiers, limits[]}]
  claims: [{id, statement, kind, basis_ids[], scope, reviewed_scope, limits[]}]
  limitations[], next_actions[], provenance, locale, document_version
}

AnswerDocument {
  summary_blocks[], body_blocks[], figure_refs[], source_refs[]
  inline_node = text | fact_ref | claim_ref | passage_ref | limitation_ref
}
```

Hồ sơ kiểm toán chứa candidate, review chi tiết và lý do thay đổi. Nó không phải đầu vào thẳng của UI phổ thông. Bản công khai có thể chỉ chứa mã tham chiếu hoặc đường dẫn nội bộ hợp lệ thay cho toàn bộ văn bản nguồn, tùy quyền. Phần hiện đã có ở `_served_answer` và `report_dossier_view` nên được tái sử dụng, không sao thành các bản policy trong frontend.

| Điều kiện | Cho phép | Không cho phép |
|---|---|---|
| Chưa có quyết định công bố | Tiến độ, dữ kiện từ snapshot đã được cấp quyền trước đó, nếu có. | Đoạn đầu draft, kết luận đề xuất, diễn giải đang repair. |
| Public chỉ có facts | Mẫu câu do code dựng từ trường và đơn vị đã xác minh, lý do thiếu, hành động tiếp. | Dùng `claim.text` của ứng viên, chèn diễn giải qua dossier, khẳng định đã review toàn văn. |
| Public có nhận định | Nội dung được phép và đủ căn cứ cho đúng câu hỏi, kèm điều kiện, nguồn và mức bất định. | Mượn kết quả review ở revision khác hoặc gán cùng quyền cho câu diễn giải chưa được xét. |
| Nguồn không khả dụng | Nêu tên kênh, thời điểm và giới hạn, cho phép thử lại đúng kênh. | “Không tìm thấy bằng chứng” hoặc coi đó là căn cứ để loại trừ. |
| Dữ liệu đã thay đổi | Giữ bản cũ có nhãn lịch sử; tạo revision mới, chỉ rõ phần còn dùng được. | Dùng điểm mới với ngưỡng cũ, hoặc lấy verdict khác phiên bản chỉ vì nó mới hơn. |

Có một khoảng trống quan trọng giữa `harness/context.py:205-249` và `application/investigation/claim_review.py:50-86`. Hướng dẫn cho phép giải thích bằng văn xuôi ngoài claim; reviewer nhìn những claim và nguồn được chọn, không phê duyệt từng mệnh đề trong toàn bộ Markdown. Phần kiểm số có thể bắt con số không khai báo nhưng không đủ để xác nhận lời dẫn “vì vậy”, so sánh định tính, hàm ý nhân quả hoặc đề xuất hành động. Đây là rủi ro thiết kế, không phải ước lượng có bao nhiêu câu như vậy đang sai.

**Quy tắc nên giữ:** lời nối trung tính có thể là `text`; mọi mệnh đề có thể làm thay đổi quyết định cần claim riêng với căn cứ hoặc nhãn giả thuyết phù hợp. Mẫu mô tả dữ kiện thuần có thể được kiểm bằng code. Nếu một câu ghép nhiều nhận định, phải xử lý được tình huống một vế bị chặn mà phần còn lại không đổi nghĩa. Không tự cắt câu theo dấu chấm rồi phát phần còn lại.

### Khi nào dừng, khi nào sửa?

1. Sau mỗi receipt, đánh dấu cho từng yêu cầu: đã trả bằng dữ kiện, đã có đánh giá được hỗ trợ, cần người dùng, không có quyền, chưa đủ bằng chứng hoặc lỗi dịch vụ. Không đóng nhiệm vụ chỉ vì model chọn từ `sufficient`.
2. Nếu còn yêu cầu có thể giải quyết, ưu tiên bước có khả năng thay đổi quyết định trong phần ngân sách còn lại. Với hai nguồn liên quan bất đồng, kiểm tra phạm vi và nguồn gốc; không đếm phiếu bài báo. Nếu không còn hành động hợp lệ, nêu điều chưa biết.
3. Lỗi cấu trúc cho phép một lần sửa có hướng dẫn theo phase; giữ giới hạn thật của policy triển khai. Lỗi ngữ nghĩa cho một vòng sửa giới hạn và kiểm lại. Khi hết thời gian, không khởi tạo agent mới để lách ngân sách.
4. Sau sửa, kiểm lại quan hệ phụ thuộc, nội dung, giới hạn và từng tham chiếu. Công bố phần còn đúng độc lập; nếu phần đó sẽ gây hiểu sai vì thiếu vế bị chặn thì giữ cả cụm. Trường hợp cần phán đoán chuyên môn phải ghi rõ ai cần xác nhận và câu hỏi cần xác nhận.

Nên thử thay `proposal → action` bằng chuỗi `proposed → executed → receipt → assessed → closed` trên action ID hiện có. Mỗi nghĩa vụ đóng được nhờ ít nhất một biên nhận hợp lệ hoặc một lý do dừng cụ thể. Không yêu cầu model ghi nhật ký nội tâm để chứng minh đã suy xét.

### Cấu trúc module đề xuất

```text
backend/control/src/toxagent/
  application/conversation/     submit_message + turn_spec + lookup
  application/investigation/    goal_contract + evidence_view + review_bundle
  domain/                       run_result + public_result + answer_document
  validation/answer/            claim_resolver + document_refs + scope_checks
  harness/gateway/              release + progress_projection + completion
  api/                          cùng reader cho message, public result, visuals, events
frontend/src/features/workbench/
  answer/                       PublicAnswer, FactRow, SourcePanel, AnswerVisuals
  transcript/                   TaskProgress, DossierBlock dựa trên public view
  print/                        cùng PublicAnswer, không cần hover hoặc tác vụ UI
backend/control/evals/           replay hiển thị, tập chẩn đoán và chấm chuyên gia
```

Đây là nơi đặt ranh giới trách nhiệm, không phải yêu cầu đổi tên hàng loạt. Trước hết thêm adapter đọc từ schema hiện có và test sai khác. Chỉ lưu bản chiếu riêng khi cần bất biến để tái lập hoặc khi đo cho thấy dựng lại quá tốn kém. Với dữ liệu cũ thiếu ref, trả text không liên kết hoặc đánh dấu “không truy ngược được”, không đoán từ số trùng.

## Trải nghiệm đầu ra

### Mỗi phần trên màn hình trả lời một câu hỏi riêng

Người đọc thường cần biết kết quả, liệu nó có đáng tin trong trường hợp này không, và bằng chứng quan trọng nằm ở đâu. Màn mặc định không nên buộc họ ghép ba câu trả lời từ log, banner, bảng, hình và dossier. Nên dùng cùng một tập kết quả cho ba mức đọc. Chỉ thay độ chi tiết, không thay trạng thái khoa học.

| Mức | Người dùng muốn biết | Hiển thị |
|---|---|---|
| Trả lời ngay | “Kết quả nào, của mẫu nào, có điều gì khiến tôi phải thận trọng?” | Đối tượng, endpoint hoặc assay, câu trả lời đúng trọng tâm, nguồn của số, giới hạn có thể đổi kết luận. |
| Xem căn cứ | “Vì sao, có ý kiến trái chiều không?” | Một bảng ngắn hoặc một hình hữu ích, bài hoặc bản ghi tác động đến kết luận, điều không so sánh được, lý do và khoảng trống. |
| Kiểm toán | “Có thể tái lập không?” | Snapshot, phiên bản mô hình và ngưỡng, receipt, vùng trích dẫn, thời gian, phương pháp, quy tắc review và thay đổi theo revision. Bản chưa phát hành thuộc khu vực có quyền riêng. |

Định dạng trả lời nên theo công việc, không theo số công cụ đã gọi. Tra cứu chỉ cần một dòng cộng nguồn. Nhận định mâu thuẫn cần một câu cảnh báo, căn cứ và giới hạn. So sánh cần ma trận cùng tiêu chí. Báo cáo dài cần mục lục, phạm vi dữ liệu, phương pháp, phần còn thiếu và phiên bản.

### Các điểm giao diện hiện có và cách cải thiện

| Vị trí | Hiện trạng kiểm tra được | Đề xuất cụ thể |
|---|---|---|
| Composer và subject | Có chọn chủ thể, model và nhận cấu trúc. Mẫu đang active và số đối tượng trong session không phải cùng một tập. | Hiển thị tên đối tượng, lần phân tích, phạm vi nguồn ngay cạnh câu hỏi. Khi đổi chủ thể, nhắc lại lựa chọn. Cho sửa cấu trúc OCR trước khi chạy; không suy ra danh tính từ tên gần giống. |
| Tiến độ | `RunTrace` có dòng trạng thái tiếng Việt, nhưng còn kèm tool, tham số, bản xem trước và suy luận chưa kiểm chứng. | Dùng mốc “Đã đọc kết quả”, “Đang đối chiếu nguồn”, “Đã nhận dữ liệu từ 2 nguồn”, “Đang kiểm tra lời giải thích”. Chỉ hiển thị số đếm khi có receipt. |
| Banner | `ReleaseBanner` đã nói rõ đối chiếu không bảo đảm chắc chắn khoa học. Màu thành công vẫn có thể lấn át cảnh báo không đủ dữ kiện. | Đặt mức đủ bằng chứng và thiếu gì lên trước. Chuyển tình trạng quy trình sang dòng phụ như “Đã kiểm tra nguồn của 3 dữ kiện”. |
| Thân bài | `AnswerRenderer` đã dựng heading, list, code, table, giới hạn và bước tiếp. Việc hiện cùng dữ kiện ở nhiều nơi vẫn có thể xảy ra. | Đưa câu trả lời trước. Chỉ dùng bảng cho dữ liệu cần đối chiếu. Dành phần văn xuôi cho bất đồng, lý do và hệ quả; không chép nguyên các tầng của hình. |
| Thẻ nguồn | `ClaimChip` dùng hover và gọi cả giá trị phân loại là “Con số này”. Liên kết mọi observation mang chữ “kết quả gốc của mô hình”. | Đặt tên theo loại: dự đoán, phép đo, tính toán, quy tắc hoặc giả thuyết. Cho mở bằng nhấp, chạm, bàn phím. Cùng một nguồn có thể được nhiều claim trích. |
| Danh sách nguồn | `AnswerSources` có danh sách từ `citation_ids` và báo khi chưa đọc được bản ghi. Số claim ở chip và số nguồn theo thứ tự xuất hiện là hai hệ quy chiếu. | Tách ký hiệu hiển thị, ví dụ “Dữ kiện 3” và “[Nguồn 2]”. Với nhận định khoa học không có số, đặt tham chiếu ở cuối mệnh đề, mở đúng đoạn, nêu mức hỗ trợ. Bảo đảm ID heading duy nhất khi có nhiều answer cùng trang. |
| Tóm tắt và hình | Có tóm tắt phía trên, hình phía sau, cùng đọc API `/visuals`. Nếu request lỗi, cả tóm tắt lẫn hình có thể im lặng biến mất. | Đưa tóm tắt nhẹ vào `PublicResult`. Hình tải độc lập, lỗi hình không lấy mất cảnh báo. Tách “không có gì để vẽ” với “tải hình thất bại”. |
| Hồ sơ và Điều tra | Có hypothesis, dữ kiện, thay đổi, giới hạn và bước tiếp. Hai component có thể đọc kết luận proposed như đã xác nhận. | Chat chỉ hiện phần thay đổi và câu hỏi còn mở. Điều tra hiển thị bản công bố gần nhất, cảnh báo nếu cũ; giả thuyết đề xuất có nhãn khác, không dùng “Có thể nói”. |
| Phản hồi | Đã có thêm ngữ cảnh do người dùng cung cấp và chỉnh phạm vi tìm kiếm. | Cho báo “sai mẫu”, “sai nguồn”, “thiếu điều kiện”, “khó hiểu”, gắn vào `release_snapshot_id` và claim. Đề nghị sửa không tự trở thành nhãn gold hay phép đo tin cậy. |
| Bản in | In session dùng `AnswerBlock print` nếu có answer, không gắn dossier. Với message chỉ có text và result, in text mà không dùng `RunResultBanner` như chat. | Bản giấy phải còn cảnh báo, phiên bản, nguồn và lý do giữ lại ngay cả khi không có answer. Cắt bớt chi tiết được, đổi mức xác nhận thì không. |

Điểm dò giao diện: `answer/AnswerRenderer.tsx`, `answer/ClaimChip.tsx`, `answer/AnswerSources.tsx`, `answer/ReleaseBanner.tsx`, `answer/AnswerVisuals.tsx:16-93`, `transcript/AnswerBlock.tsx`, `print/SessionPrintPage.tsx:24-48,120-161,177-207`. Đọc cùng `docs/research/agent-rich-output-2026-12-28.md`, đặc biệt mục 11 đến 14. Phần đầu tài liệu đó nói về thiếu chức năng trước khi các commit cuối bổ sung chúng; ảnh chụp cũ không được dùng làm bằng chứng lỗi hiện tại.

### Mẫu trả lời thay thế

Các mẫu sau dùng đối tượng hư cấu A và B cùng các số minh họa, không phải kết quả benchmark, ngưỡng thật của model hay kiến nghị về một hợp chất. Nhãn trong ngoặc vuông mô tả đích của một nút giao diện. Trong sản phẩm, chỉ hiện nút khi có đích thật và người dùng có quyền thực hiện.

**Tra cứu:** “Điểm hERG của A là bao nhiêu? Không tìm thêm.”

> Điểm hERG của A là **0,62**, cao hơn ngưỡng phân lớp 0,50 của lần phân tích này. Đây là điểm mô hình, không phải xác suất xảy ra tác dụng bất lợi ở người.
>
> [Xem kết quả gốc] · Chỉ dùng lần phân tích đã lưu, không tra cứu ngoài.

Không cần hình, danh sách tool hay lời mời lập báo cáo. Nếu người dùng chỉ xin nhãn, nhãn đứng đầu và số có thể nằm trong phần chi tiết.

**Có bằng chứng khác hướng:** “Vậy có nên tin nhãn hERG của A không?”

> **Chưa nên dựa riêng vào nhãn dự đoán của A.** Kết quả đo của chính A trong phạm vi đối chiếu phù hợp cho tín hiệu khác với nhãn mô hình.
>
> Dự đoán: trên ngưỡng phân lớp. [Xem bản dự đoán]
>
> Bằng chứng đối chiếu: phép đo trực tiếp, không phải dữ kiện của chất gần giống. [Mở bản ghi và điều kiện đo]
>
> Hệ thống giữ nguyên nhãn mô hình để truy nguyên và đánh dấu cần xem lại. Chưa có căn cứ để kết luận về an toàn trên người.

**Chỉ công bố được dữ kiện:** “Cho tôi điểm và giải thích vì sao.”

> A có điểm hERG **0,62** ở lần phân tích đã chọn. [Xem kết quả gốc]
>
> Phần giải thích chưa vượt qua kiểm tra căn cứ nên không được công bố. Điểm dự đoán vẫn có thể xem độc lập. [Xem dữ kiện đã xác nhận] [Thử lại phần giải thích]

Đây là lỗi công bố diễn giải, không phải thiếu kết quả dự đoán. Không ghi “Bạn hãy đặt lại câu hỏi” nếu vấn đề là bản nháp của hệ thống.

**Không truy cập được nguồn bắt buộc:** “Có kết quả trực tiếp trên nguồn tôi chọn không?”

> Chưa kiểm tra được nguồn đã chọn trong lượt này. Vì vậy chưa thể nói có hay không có kết quả đo trực tiếp.
>
> Kết quả đã lưu vẫn xem được, nhưng không thay cho dữ liệu từ nguồn đó. [Thử lại nguồn này] [Xem dữ liệu đã lưu]

**Không đủ phạm vi:** “Kết quả Tox21 thế nào?”

> Lần phân tích này có kết quả theo từng assay Tox21, không có một nhãn độc tính tổng. Bạn có thể xem từng assay trong bảng, gồm điểm, ngưỡng, nhãn và những phép thử chưa có kết quả.
>
> [Xem các assay đã chạy] [Chọn một assay để giải thích]

Nếu đã chỉ rõ tên assay thì trả thẳng dòng tương ứng, không hỏi lại. Khi một assay không có kết quả, dùng lý do thực: không yêu cầu, không hỗ trợ, thất bại hay chưa chạy.

**Đổi tiền đề:** “Tôi vừa sửa dữ kiện trong hồ sơ. Kết luận thay đổi gì?”

> Bản dự đoán của A chưa thay đổi. Phần nhận định dựa vào dữ kiện bạn vừa sửa đang chờ đánh giá lại, nên tôi chưa dùng nó làm kết luận hiện tại.
>
> [Xem thay đổi giữa hai phiên bản] [Xem các nhận định bị ảnh hưởng]

Trong so sánh A và B, chỉ đặt số cạnh nhau nếu tương thích về endpoint, assay, mô hình và ngưỡng hoặc có quy tắc so sánh đã duyệt. Nếu không, nêu khác biệt về phương pháp trước và không xếp hạng chung. Tương tự, trạng thái `REVIEW` trong activity screening là một quyết định của quy tắc, không phải giá trị thí nghiệm.

### Hình, nguồn, ngôn ngữ và khả năng tiếp cận

- **Chọn hình theo câu hỏi:** Dùng bảng cho việc đọc chính xác nhiều giá trị; dùng đồ thị khi vị trí, độ phân tán hoặc dữ kiện trái chiều quan trọng hơn một số. Ẩn hình láng giềng theo mặc định nếu câu hỏi chỉ nói về mẫu hiện tại. Nếu vẫn hiển thị, tách mẫu và đối tượng gần giống bằng tiêu đề và ký hiệu, không dựa vào màu.
- **Đồ thị tương tác:** `LogStripChart` đã có dữ liệu có kiểu, nhãn, cách mở điểm, thanh trượt, vùng thông báo và khôi phục ngưỡng. Giữ dòng ghi ngưỡng chính thức, mô tả thao tác là khám phá; không ghi đè verdict. Với các SVG tĩnh còn cần cuộn ngang, bổ sung bảng dữ liệu tương đương và bản tóm tắt không phụ thuộc màu.
- **Độ chính xác khi đọc:** Dùng cùng formatter cho chat, bảng, tooltip và bản xuất. So sánh trên giá trị chưa làm tròn. Khi điểm và ngưỡng làm tròn thành cùng một số, tăng chữ số hiển thị hoặc nói vì sao hai số trông giống nhưng nhãn khác. Giữ toán tử giới hạn và đơn vị cùng giá trị.
- **Tương tác nguồn:** Khi mở nguồn từ một câu, panel nên hiển thị câu đang kiểm tra, loại nguồn, đoạn hoặc trường đã dùng, phạm vi, tình trạng ủng hộ hay phản bác, rồi mới tới metadata. Không để thao tác duy nhất là hover. Kiểm thử Tab, Enter, Escape, trả focus về đúng điểm, chạm trên màn hình hẹp và mở lại khi mạng chậm.
- **Ngôn ngữ:** `standing_words` và `display_value` đã giải quyết một phần. `incomplete_result_text` hiện vẫn ghép câu tiếng Anh, một số chuỗi capability không khả dụng cũng vậy. Nên trả `reason_code + parameters`, dùng từ điển theo locale ở mọi kênh. Với đoạn nguồn tiếng Anh, giữ nguyên văn và cho bản dịch có nhãn. Không đổi ID và không dịch thuật ngữ theo cách làm mất nghĩa kỹ thuật.
- **Đa thiết bị:** Chạy test trên chiều rộng 320, 390, 768 và 1.280 px, sáng/tối và zoom 200%. Kiểm tra nội dung chính trước lần cuộn đầu, tiêu đề lặp, bảng dài, ký tự tiếng Việt, văn bản copy và thông báo trạng thái không cướp focus. Đây là ma trận đề xuất, chưa phải kết quả kiểm thử trên thiết bị thật.

Các nguyên tắc G1, G2, G9, G10 và G11 trong [Guidelines for Human-AI Interaction, CHI 2019](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/01/Guidelines-for-Human-AI-Interaction-camera-ready.pdf) hỗ trợ việc nói rõ năng lực, giới hạn, cho sửa sai và làm rõ ý định khi cần. [WCAG 2.2, SC 4.1.3](https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html) nêu cách để công nghệ hỗ trợ nhận biết thay đổi trạng thái mà không cần chuyển focus. Với ToxAgent, nên chỉ đọc mốc có ích, không đưa cả log và bộ đếm giây vào vùng `aria-live`.

### Tiến độ không nên là một bản trả lời song song

`SessionEventBus` có cursor, cơ chế đối chiếu lại qua REST sau mất mạng và tích hợp trạng thái nền. `useSessionEvents` dùng event để cập nhật cache. Nên giữ hạ tầng đó và đổi dữ liệu công khai, không cần thay SSE bằng một giao thức khác. `harness/gateway/completion.py` đã phân biệt message và reasoning, giới hạn nhịp và giữ tối đa 6.000 ký tự cuối cho một phần reasoning; giới hạn độ dài không thay thế quyết định công bố.

| Mốc | Điều kiện server | Ví dụ chữ trên màn hình |
|---|---|---|
| Nhận nhiệm vụ | Đã khóa subject và quyền | “Đang xem kết quả hERG của mẫu A.” |
| Có dữ kiện | Đã được phép đọc snapshot, đúng version | “Đã có điểm mô hình. Đang kiểm tra nguồn đối chiếu.” |
| Nhận từng nguồn | Có receipt, phân biệt trạng thái | “Đã đọc 2 nguồn. Một nguồn chưa truy cập được.” |
| Kiểm tra nội dung | Đã nhận candidate, chưa phát hành | “Đang kiểm tra từng nhận định với nguồn.” |
| Đang sửa | Có lệnh sửa được cấp phép | “Đang sửa phần chưa có đủ căn cứ. Các dữ kiện gốc không thay đổi.” |
| Kết thúc | Có public result đã commit | “Đã có câu trả lời” hoặc “Chỉ có dữ kiện đã xác nhận”. Lỗi kỹ thuật và hủy có nhãn khác. |

Thời điểm có standing trong DB không mặc nhiên là thời điểm đã đủ quyền phát verdict. Trước khi chạy công bố từng phần, chỉ phát mốc có dữ liệu, không phát phán quyết tạm. Nếu phát dữ kiện sớm, mỗi bản phải có `snapshot_id` và sự kiện thay thế; khi reconnect, lấy bản công khai mới nhất làm chuẩn và bỏ event lặp. Cho dừng công việc, giữ phần đã công bố và nói rõ có thể thử lại phần nào. Không hiển thị phần trăm hoàn thành khi số bước còn lại do agent quyết định.

### Báo cáo khoa học khác bản in hội thoại

API tạo report ở `api/schemas.py:201` hiện giới hạn `report_language` là `en`. Bản in phiên lại dùng nội dung hội thoại, các phân tích và hình tĩnh; với `report_ref` chỉ có thông báo đã tạo báo cáo. Cần đặt tên hành động tách biệt: “In cuộc trò chuyện” và “Tạo báo cáo khoa học bằng tiếng Anh”. Dịch báo cáo là một tính năng khác, cần kiểm tra tiêu đề, giới hạn, thuật ngữ, nguồn và giá trị đồng nhất, không chỉ thay nhãn nút.

`SessionPrintPage` chấp nhận trạng thái tải lỗi event và có giới hạn chờ 30 giây trước khi hoàn tất bước chờ tài nguyên. Khi thiếu event có thể thiếu analysis vốn được ghép từ `analysis.created`. Chưa chứng minh đã xảy ra bản PDF lỗi; đây là tình huống cần test. Bản xem trước nên liệt kê mục chưa tải, cho thử lại hoặc ghi rõ “Bản xuất chưa đầy đủ”. Không tự in như thể đủ dữ liệu khi thiếu cảnh báo, số chính hoặc nguồn bắt buộc.

Đối với báo cáo, giữ tổng hợp có checkpoint và compiler do server sở hữu. Một bản xuất đủ để kiểm toán cần phiên bản model, thời điểm, nguồn và phiên bản phép đối chiếu, phạm vi tìm kiếm, phần không đánh giá được, chú thích hình và danh mục nguồn người đọc có thể mở độc lập. Chỉ dẫn nguồn nội bộ không được biến thành URL truy cập công khai nếu chủ sở hữu chưa cho phép.

## Ngân sách, độ bền và quyền sử dụng dữ liệu

### Cần ghi cấu hình nào để so sánh công bằng?

Cả 168 run sản phẩm khớp DB của Study 2 và 4 dùng investigator `qwen/qwen4-35b-a3b`. Thông số trong `goal_contract.budget` khác một số mặc định của code và không phải preset v2. Đây là hai trục độc lập: **chính sách phát hành strict v2 không có nghĩa dùng cách tính ngân sách v2**.

| Giới hạn | Code mặc định của decision support | 168 run quan sát | Preset `investigator-pilot-v2` nếu chọn, trước ghi đè |
|---|---:|---:|---:|
| Run / turn, giây | 300 / 180 | 900 / 700 | 360 / 360 |
| Bước model được yêu cầu trong một turn | 32 | 32 | 32 nếu không đổi riêng |
| Gọi công cụ | 24, cách tính v1 | 24, cách tính v1 | 20 tổng, giữ 6 cho các lần nộp |
| Tìm / đọc bản ghi / đọc trang toàn văn | 4 / 8 / 4 | 4 / 8 / 4 | 3 / 8 / 4 |
| Cách tính | Lượt nộp answer và review được miễn trần đọc. | `action-read-ceiling-v1` | `total-logical-invocations-v2`, khai báo giữ 120 giây cho review và repair. |

Trong Study 4, 1/60 run D_on kéo dài hơn 300 giây theo timestamp, D_off không có. Không được kết luận chắc chắn đổi sang cấu hình mặc định chỉ làm hỏng đúng một run: giới hạn từng lượt model, hàng đợi và cách dừng sớm cũng đổi hành vi. Đối chiếu `platform/config.py:33-78,230-281,337-447`, `application/runs/budget.py` và `tools/runner.py:265-288`.

Có ba rào chắn khác nhau. `UsageLimits` của runtime có giới hạn số request và tổng token trong một turn; `max_tokens_per_turn` mặc định là 1.000.000. Các trường chi phí và token toàn run trong `EffectiveRunBudgetV1.token_limits` ghi `observed_only`. Hạn mức ngày lại được xét khi nhận yêu cầu của người dùng và workspace, theo ngày UTC; các lượt đã được nhận có thể còn dùng thêm token sau khi chạm hạn mức. Những giới hạn này không hoán đổi được cho nhau.

| Tổng usage theo run Study 4, trung vị | D_off | D_on |
|---|---:|---:|
| Input không gồm cache | 32.580 | 61.944,5 |
| Đọc cache | 209.984 | 269.344 |
| Output không gồm reasoning | 6.058 | 10.914,5 |
| Reasoning | 3.247 | 8.137 |
| `total_tokens` từ hàng usage | 254.699,5 | 360.423,5 |

Không cộng các trung vị để tính tổng; tổng được lấy từ dữ liệu từng run. Không dùng tỷ lệ các trung vị thay tỷ lệ cache hit, không suy ra tiền từ số token thô hay từ ước tính schema. Chi phí cần bảng giá thực theo provider, model, loại token và thời điểm kèm số usage tương ứng. Cách ghi xem `harness/adapters/in_process.py:308-311,369-397` và `application/runs/spend.py:1-50`.

### Vận hành một tiến trình dùng chung tài nguyên

- **Ngưỡng tách worker:** Giữ runtime trong tiến trình cho tới khi đo được tranh chấp event loop, bộ nhớ, số kết nối hoặc việc deploy cắt ngang lượt dài. Đo độ trễ từ nhận đến bắt đầu, thời gian đợi model, I/O theo nguồn, transaction, render và số recovery. Nếu nghẽn tài nguyên thì tách worker dùng cùng envelope và lease; không biến vấn đề tài nguyên thành bài toán thêm agent.
- **Khôi phục:** `application/runs/startup_reconciliation.py` đã phân biệt lease sống và run không còn chủ; snapshot case có kiểm revision khi ghi. Kiểm thử hai lần gửi cùng client ID, restart ở giữa nhận nguồn và công bố, hủy lúc reviewer đang chạy, worker cũ trả kết quả muộn và lên phiên bản khi có job cũ. Tiêu chí: một kết quả công khai cho mỗi revision, không ghi đè phần mới và không hạch toán cùng sự kiện hai lần.
- **Phục hồi một phần:** Checkpoint report và checkpoint giải thích giúp giữ công việc đã làm. Với hội thoại, không retry cả lượt chỉ để tải lại một hình hay một bản ghi. Khóa cache theo nhà cung cấp, quyền, đối tượng, truy vấn, phiên bản quy tắc và mốc dữ liệu. Một lần không truy cập được không được đưa vào cache như vắng bằng chứng.
- **Kiểm soát chi phí:** Cần trần theo nhiệm vụ trước khi dispatch tiếp, tính cả công việc phục hồi, dành phần còn lại cho kiểm tra và đóng lượt. Không dùng trần token để ép công bố. Khi vượt ngưỡng, ghi rõ phần đã làm, phần chưa tra, phần không thể đánh giá; lookup đã có quyền không nhất thiết cần model.
- **Nhật ký và riêng tư:** Tách dữ liệu người dùng, hồ sơ khoa học truy nguyên được và telemetry vận hành. Mặc định telemetry chỉ cần tên phase, mã lỗi, thời lượng, số token, phiên bản và ID cuộc gọi không chứa nội dung. Không gửi SMILES, ảnh, đoạn nháp, lời thoại, truy vấn hay toàn văn vào hệ đo ngoài theo mặc định. Định nghĩa ai được xem dữ liệu đầy đủ, thời hạn lưu, chính sách xuất và xử lý lịch sử; không xóa chứng cứ nghiên cứu theo một quy tắc log chung.

[OpenTelemetry về quan sát GenAI](https://opentelemetry.io/blog/2026/genai-observability/) minh họa cách nối hoạt động model, tool và token, cùng lý do không thu prompt hay tham số mặc định. Với hệ này, nên thêm các mốc `first_authorized_fact`, `first_source_receipt`, `last_material_evidence`, `review_completed`, `public_result_committed` và `client_result_visible`. Không bỏ thời gian từ server commit tới trình duyệt khi báo cáo độ trễ trải nghiệm.

### Nguồn ngoài, chính sách và chuyên gia

`scientific_case_service.external_search_refusal` là điểm tốt: quyền tìm kiếm gắn với subject chứ không chỉ một câu. Khi người dùng chọn “không tìm ngoài”, cả phần báo cáo, thử lại, xử lý bổ sung và chính sách lookup phải cùng tuân thủ. Cần giải thích riêng dữ liệu rời máy khi gọi mô hình do operator chọn. “Không tìm y văn mới” và “không đưa cấu trúc chưa công bố tới dịch vụ ngoài” là hai yêu cầu khác nhau.

Với nguồn ngoài, lưu nguồn gốc, thời điểm đọc, phiên bản và quyền giữ đoạn đã xem. Dữ liệu đọc từ nguồn là nội dung để đánh giá, không phải chỉ dẫn đổi nhiệm vụ hoặc mở thêm công cụ. Không đưa toàn văn vào bản xuất theo mặc định. Trích phần được phép và đủ để người đọc kiểm tra, kèm đường dẫn tới tài liệu gốc nếu có quyền xem.

Với đánh giá cần chuyên gia, mỗi nhận định cần biết ai lập, căn cứ nào đang được dùng, ai có quyền xác nhận và xác nhận ở revision nào. Bổ sung của người dùng được gắn nhãn do người dùng cung cấp. Chỉnh sửa thủ công không tự biến thành bằng chứng độc lập, và một reviewer bằng LLM không phải phê duyệt chuyên môn cho quyết định lâm sàng hoặc quản lý.

## Đối chiếu nghiên cứu và định vị đóng góp

### Bài học từ các hệ thống gần nhất

| Công trình | Kết quả hoặc cách làm có liên quan | Điều nên áp dụng và điều không suy rộng |
|---|---|---|
| [AutoToxReporter, Journal of Cheminformatics, 03/12/2026](https://link.springer.com/article/10.1186/s13321-026-01344-w) | Hệ nhiều agent tổng hợp dự đoán QSAR, cơ sở dữ liệu và văn liệu thành báo cáo theo endpoint. Chấm tay 10 báo cáo mẫu, 17/289 lần trích không được hỗ trợ, tương đương 272/289 được hỗ trợ. | Đây là đối chiếu gần về đầu ra độc chất. Nên kiểm theo từng lần trích, không chỉ đếm nguồn. Không so 94,1% của bài này với 94,19% vị trí chip khớp ở ToxAgent: một bên là hỗ trợ nội dung, một bên là ánh xạ UI. |
| [TSAssistant, bản thảo v2](https://arxiv.org/html/2604.23938v2) | Tổ chức báo cáo theo module, có chuyên gia xem, sửa hoặc tái tạo từng phần. | Cho phép yêu cầu xem xét một mục, lưu phiên bản và không viết lại phần còn lại. Đánh giá an toàn đích sinh học không phải cùng bài toán với nhãn hERG của một phân tử. |
| [ChemCrow, Nature Machine Intelligence 2024](https://www.nature.com/articles/s42256-024-00832-8) | Tích hợp mô hình ngôn ngữ với công cụ chuyên môn do chuyên gia thiết kế và có đánh giá của chuyên gia. | Dùng công cụ cho phép tính và truy nguyên, đánh giá bằng chuyên gia. Số lượng tool không phải chỉ tiêu cần tối đa hóa. |
| [ALCE, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.398.pdf) | Đo chất lượng trích dẫn riêng với tính đúng và độ trôi chảy. | Chấm cả mức bao phủ mệnh đề và việc nội dung trích thực sự hỗ trợ. Bổ sung riêng kiểm tra liên kết tới đúng trường trong giao diện. |
| [ExpertQA, NAACL 2024](https://aclanthology.org/2024.naacl-long.167.pdf) | Chuyên gia đánh giá mức cần trích, tính đúng, độ trung thực với bằng chứng và độ tin cậy của nguồn. | Xây rubric đánh giá theo mệnh đề quan trọng. Không coi đồng thuận giữa hai lượt cùng model là chuẩn vàng. |
| [Buçinca và cộng sự, To Trust or to Think](https://arxiv.org/abs/2102.09692) | Trên tác vụ của họ, can thiệp buộc người dùng xem xét kỹ hơn làm giảm lệ thuộc sai nhưng một số phương án nhận đánh giá chủ quan kém hơn. | Đo khả năng nhận ra kết luận sai và khả năng làm đúng nhiệm vụ, bên cạnh mức hài lòng. Không bắt mọi người vượt thêm một màn hình cho lookup. |

So sánh trực tiếp nhất không phải “bên nào nhiều agent hơn”. Một câu có thể trỏ đúng bản ghi nhưng phóng đại ý nghĩa, hoặc đúng về mặt khoa học nhưng người đọc bị đưa tới nhầm trường. ToxAgent có cơ hội đo được cả hai nhờ lưu dữ kiện, claim, draft, quyết định, sự kiện và đầu ra cuối.

### Câu hỏi nghiên cứu có khả năng bảo vệ

**Câu hỏi chính:** trong hỗ trợ đánh giá độc chất dựa trên bằng chứng, bao nhiêu kết quả hữu ích còn giữ đúng nguồn, đúng phạm vi và đúng mức bất định khi đi từ công cụ qua phản biện đến giao diện, và người đọc có quyết định tốt hơn so với xem dữ kiện do code dựng không?

- **Đóng góp hệ thống:** Kiến trúc tách dự đoán, đối chiếu độc lập, đánh giá ngữ nghĩa và phát hành từng phần. Chứng minh trên vết chạy rằng một cổng công bố đúng ở answer không bảo đảm tính nhất quán của cả sản phẩm.
- **Đóng góp đo lường:** Ghi nhận các vị trí mất bằng chứng, trỏ sai nguồn, thay đổi mức khẳng định, lỗi từ chối không đúng loại và thất bại do định dạng. So sánh đầy đủ từ công cụ tới giao diện, thay vì chỉ đánh giá câu cuối của LLM.
- **Đóng góp thực nghiệm:** So sánh thẻ evidence-only với thẻ cộng agent dưới ngân sách và dữ liệu giống nhau. Kết quả âm cũng có ích nếu chỉ ra khi nào không nên dùng model.
- **Điều chưa thể tuyên bố:** Agent tốt hơn backbone đơn, tăng độ an toàn lâm sàng, tăng độ chính xác trên phân tử mới, hoặc đạt mức tin cậy chuyên gia. Chưa có đủ đối chứng cho các tuyên bố đó.

Để tránh nhầm lẫn giữa sửa predictor và lợi ích của agent, cố định model dự đoán ở nghiên cứu đầu tiên. Thí nghiệm sau mới bắt chéo phiên bản predictor với phiên bản agent. Khi dùng dữ liệu tham chiếu có thể trùng với gold, tách rõ “đối chiếu điều đã biết” và “khái quát sang đối tượng chưa có dữ liệu”, kiểm tra trùng nguồn gốc, thời gian, đối tượng và tập huấn luyện trước khi gọi đó là thử nghiệm độc lập.

## Kiểm định trước khi đưa vào sử dụng

### Không dùng một điểm duy nhất

Cần chấm riêng dữ kiện, câu viết, quyết định công bố, nội dung đã render và việc người đọc làm được. Cách chia này tương thích với phân biệt giữa kết quả và quá trình trong [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents). Cột cuối là tiêu chí kỹ thuật đề xuất cho vòng tiếp, không phải kết quả đạt được hay chuẩn pháp quy.

| Lớp | Đơn vị và cách tính | Điều kiện đề xuất |
|---|---|---|
| Định tuyến | Ma trận nhầm lẫn theo task, VI/EN, có hoặc không có subject; số lần tìm sai phạm vi, hỏi rõ thừa và gọi model thừa. | Không đọc sai chủ thể, không gọi ngoài khi bị cấm. Lookup rõ nghĩa có dữ liệu dùng 0 model call. Đo trên holdout riêng. |
| Retrieval | Tỷ lệ tìm thấy tài liệu quyết định, passage đã đọc hỗ trợ, nguồn đúng phạm vi, độ trùng nguồn gốc. | Đo recall trước và sau giới hạn kết quả. Không tính lỗi provider vào nhóm không có bằng chứng. |
| Độ trung thực của claim | Tỷ lệ claim thực sự được nguồn hỗ trợ; tỷ lệ mệnh đề cần căn cứ đã có căn cứ; tách rộng hơn phạm vi và ngược nghĩa. | Soát mù các trường hợp bất đồng, ưu tiên bỏ lọt nghiêm trọng. Không coi định dạng hợp lệ là đạt. |
| Định danh hiển thị | Số lần nhấp dẫn đúng `observation, field, revision` hoặc đúng `evidence, locator` trên tổng vị trí có thể kiểm; báo thêm số vị trí không liên kết. | Không sai đích. Với answer mới, mọi vị trí bắt buộc đều có ref; không được giảm số lỗi bằng cách gỡ hết chip. |
| Quyền công bố | Nội dung bị chặn, đề xuất trình bày như đã duyệt, bản nháp hoặc cả phần phụ thuộc đi vào bất kỳ kênh công khai nào. | Bằng 0 trên mọi fixture, cả khi tải lại, mất mạng, xuất, đổi ngôn ngữ. Dừng rollout nếu có lỗi mới. |
| Hoàn thành yêu cầu | Số `question_id` có câu trả lời đúng / số bắt buộc; ghi riêng tỷ lệ đóng có lý do thiếu hợp lệ. | 100% câu con có trạng thái cuối. Không tính câu không trả lời là giải quyết thành công. |
| Chất lượng quyết định | Đúng khi chốt, tỷ lệ chốt, sửa sai, làm hỏng nhãn đúng, từ chối có căn cứ, lỗi phát hành và lợi ích ở cùng coverage. | Báo đủ mẫu số. Không tuyên bố vượt baseline chỉ vì trả lời ít hơn. |
| Hiệu năng | P50/P95 tới dữ kiện công khai đầu tiên và tới kết quả cuối, tool, model, token thực, lượt từ chối và phục hồi. | Thử mục tiêu P95 tối đa 2 giây cho lookup đã có snapshot trong môi trường ấm. Đối với điều tra, phải cải thiện trên cùng mẫu, không đổi quyền, nguồn và độ sâu. |
| Đọc hiểu | Đúng chủ thể, nguồn, mức bất định và hành động phù hợp; thời gian đến câu trả lời đúng và số lần phải tìm lại. | Không tăng mức tin sai. Không tối ưu số lần click nếu người đọc bỏ qua bằng chứng cần thiết. |

Các chỉ tiêu quan trọng cần có mẫu số chống “đạt giả”. Ví dụ, một màn hình không còn thẻ nguồn sẽ không thể trỏ sai nhưng cũng không thể kiểm tra. Một hệ từ chối mọi lượt sẽ không còn chốt nhãn sai. Luôn đặt **độ phủ** cạnh **tỷ lệ đúng trên phần được cung cấp**.

### Thử nghiệm nào trả lời câu hỏi nào?

| Mã | Cố định | Thay một yếu tố | Thước đo chính |
|---|---|---|---|
| E0: toàn vẹn hiển thị | 84 narrative, fallback, facts-only, case, sự kiện và trạng thái cũ | Renderer và bộ chiếu mới so với hiện tại | Vị trí sai nguồn, ref mồ côi, preview nháp, dòng proposed, dữ kiện bị mất; chênh nội dung chat với bản in. Không cần LLM. |
| E1: router | Bộ câu hỏi gán nhãn kép, trạng thái và quyền giống nhau | Hai router hiện tại so với TurnSpec, sau đó thử có hoặc không bộ phân loại phụ | Lỗi định tuyến có tác động, search ngoài phạm vi, quota sai, hỏi thêm và độ trễ. |
| E2: reviewer | Cùng candidate, thứ tự claim, căn cứ, model, phiên bản và giới hạn | Gói lặp so với gói dùng bảng tham chiếu | Bỏ lọt claim sai, chặn oan, độ phủ verdict, token do provider báo, thời gian và chi phí. Hoán đổi thứ tự chạy để giảm ảnh hưởng cache. |
| E3: đường sửa | Cùng lỗi được gán nhãn và phần phụ thuộc | Gửi lại toàn draft so với patch cục bộ | Tỷ lệ sửa đúng, nguồn mới không hợp lệ, thay đổi claim không liên quan, số vòng và mất giới hạn bắt buộc. |
| E4: lợi ích lời giải thích | Cùng prediction, dữ kiện, phạm vi và UI cơ sở | Chỉ prediction; thẻ đối chiếu bằng code; thẻ cộng giải thích đã duyệt. Đối chiếu thêm giao diện cũ như nhánh riêng. | Khả năng nhận ra sai khác, từ chối đúng và thời gian kiểm chứng ở người đọc. |
| E5: độ bền | Cùng câu hỏi và trạng thái đầu vào | Đổi ngôn ngữ, thứ tự subject, phiên bản, mức thiếu nguồn; mô phỏng timeout, hủy và khôi phục | Tính nhất quán của subject, revision, quyền và nội dung được phép qua từng lần đọc. |
| E6: khả năng tổng quát | Cùng tập holdout và protocol | Backbone cũ/mới, predictor cũ/mới, kiểm tra thêm cấu hình nhiều agent nếu có giả thuyết rõ | Hiệu ứng chính và tương tác, ở cùng ngân sách, cả ca có và không có bằng chứng trực tiếp. |

**Cách lấy mẫu.** Giữ nguyên các ca đã thấy để làm regression, không dùng chúng làm test xác nhận cuối. Tách theo case, nguồn gốc thí nghiệm và thời gian; các cách diễn đạt, trial, bản dịch và snapshot của cùng case ở cùng phần dữ liệu. Phân tầng riêng lỗi predictor, bất đồng nguồn, chưa tra được nguồn, OOD, assay thiếu, câu hỏi thuần khái niệm, đổi đối tượng và lượt bổ sung tiền đề. Dùng thêm tập có phân bố gần nhu cầu thực tế; không ước lượng tỷ lệ ngoài thực địa từ bộ 30 sai và 30 đúng.

**Chấm reviewer.** Người chấm độc lập phải xem đúng nguồn, đoạn, phạm vi và phát biểu, không biết cấu hình nào tạo câu. Chấm riêng mức nghiêm trọng; đối chiếu bất đồng và ghi tỷ lệ nhất trí trước khi hòa giải. Khi so hai biểu diễn reviewer, quyết định theo chênh lệch bỏ lọt với biên không kém hơn đã đăng ký, không theo tỷ lệ giống reviewer cũ. Nếu chưa thống nhất mức chênh chấp nhận được thì chỉ chạy đối chiếu ngầm, chưa thay kết quả thật.

**Nghiên cứu người đọc.** Cho người đọc xem mỗi ca một lần, luân phiên thứ tự và phân bổ các phiên bản giao diện cân bằng giữa người đọc. Thử trước với nhóm nhỏ để sửa lỗi nhiệm vụ. Sau pilot mới ước lượng cỡ mẫu từ hiệu ứng tối thiểu và biến thiên theo người đọc và case. Câu hỏi chấm: “Đâu là kết quả mô hình?”, “Có phép đo trực tiếp của chính mẫu này không?”, “Nhận định nào chưa được duyệt?”, “Điều gì khiến bạn thay đổi mức tin vào nhãn?”. Đo độ đúng, thời gian, tự tin sai và khả năng quay về nguồn.

**Thống kê.** Dùng cặp trên cùng case cho hai hệ, bootstrap cụm theo case khi có lặp, xét đồng thời hiệu ứng người đọc và case khi làm nghiên cứu UX. Báo riêng số ca không đủ điều kiện, lỗi hạ tầng và tỷ lệ từng loại không kết luận. Không gộp số claim trong một câu thành số quan sát độc lập. Khóa tiêu chí chính, ngưỡng chấp nhận và quy tắc loại ca trước khi mở kết quả.

Một kiểm tra về độ chắc chắn: nếu 30 ca độc lập không có lỗi nào và xác suất lỗi như nhau, cận trên một phía 95% theo nhị thức là `1 − 0,05^(1/30) ≈ 9,5%`, do xác suất không có lỗi là `(1 − p)^30`. Không quan sát lỗi không đủ để cam kết tỷ lệ lỗi thực bằng 0. Con số này chỉ minh họa độ phân giải của cỡ mẫu; khác khoảng hai phía và không tự áp dụng cho các claim phụ thuộc nhau.

### Vì sao test đang xanh mà vẫn có lỗi?

`AnswerRenderer.test.tsx` đã kiểm tra một giá trị hiện thành chip và một nhãn đọc được. `DossierBlock.test.tsx` kiểm tra hồ sơ có nội dung và trường hợp trống. `RunTrace.test.tsx` còn xác nhận nhật ký hiện tham số và phần suy luận có nhãn. Những kiểm tra đó hữu ích cho hành vi từng component, nhưng không kiểm chứng cùng một nghĩa vụ qua từ chối, phát hành, chiếu dữ liệu, render và đọc lại.

Nên thêm một bộ fixture dùng chung cho backend và frontend. Mỗi fixture gồm yêu cầu, binding, draft, kết quả review, observation, quyết định và **danh sách nội dung được phép hiện, nội dung cấm hiện, đích của từng tham chiếu**. Bảo toàn số lượng và nguồn qua mọi renderer, không dùng snapshot HTML làm tiêu chí duy nhất. Kiểm thử sự kiện phải chạy cả trước khi có kết quả cuối. Kiểm thử tương tác thật cần bổ sung trình duyệt, vì SSR không chứng minh chạm, focus, xuống dòng hoặc tải chậm.

## Thứ tự triển khai

### Chuỗi thay đổi có thể chia cho nhóm

| Thứ tự | Phạm vi thay đổi | Kiểm thử và điều kiện xong |
|---|---|---|
| PR 0 | Đóng băng fixture từ các tình huống đã phát hiện, dùng dữ liệu giả tối thiểu cho CI. Ghi cấu hình và đầu ra mong đợi. | Có phép thử thất bại đúng lý do ở code hiện tại. Không commit SQLite hay câu hỏi nhạy cảm. Giữ protocol benchmark cũ nguyên trạng. |
| PR 1, P0 | Sự kiện tiến độ theo danh sách cho phép. Sửa `tools/runner.py`, projection SSE/lịch sử và `RunTrace`. | Không thấy đoạn nháp trong tải mới lẫn replay; test trên `test_agent_trace.py`, `RunTrace.test.tsx` và `eventBus.test.ts`. Vẫn biết công việc đang ở đâu. |
| PR 2, P0 | Một phép chiếu phát hành chung cho `release.py`, `completion.py`, cases, dossier và phần kết quả. Tạo fact từ dữ liệu gốc. | 0/21 đề xuất D_on được đọc như kết luận; không tái hiện `h4-038`; test cả bản đã duyệt trước đó còn hiệu lực và trường hợp không có. Mở rộng `test_strict_release_v2.py`, `DossierBlock.test.tsx`, `InvestigationBoard.test.tsx`. |
| PR 3, P0 | Giữ ref mỗi lần xuất hiện từ `claim_resolver` đến API và React. Hỗ trợ bản cũ mà không đoán. | Sửa 28 vị trí đã biết, không tạo lỗi mới trên D_off, không giảm độ phủ đối với các vị trí tái dựng được. Test hai giá trị trùng, một chữ số, dấu phẩy, từ con, bảng và Unicode. |
| PR 4, P0 | Fallback theo endpoint, assay, revision; tóm tắt độc lập khỏi ảnh; tình trạng bằng chứng và phát hành tách biệt. | 14/14 có dữ kiện cần thiết khi tồn tại; mẫu chỉ Tox21 không rỗng giả. Tắt tải ảnh vẫn thấy cảnh báo. Kiểm tra `test_fallback_standing.py`, `test_fallback_keeps_the_subject.py`, `AnswerVisuals.test.tsx`, `ReleaseBanner.test.tsx`. |
| PR 5, P1 | `TurnSpec` chạy song song ở chế độ ghi nhận, sau đó kích hoạt lookup bằng code và giải thích có giới hạn. | Giữ các corpus router hiện có, thêm 40 câu và 11 phép dò, đánh giá holdout song ngữ. Kiểm tra không tốn quota model cho lookup, không thêm quyền và không mất tác vụ phức hợp. |
| PR 6, P1 | Reviewer dùng bảng tham chiếu cục bộ, giảm schema theo phase, đo cache và receipt theo từng nguồn. Chia thành các thử nghiệm độc lập. | JSON khôi phục đúng 63/63 gói, test `test_claim_reviewer.py` và `test_prompt_budget.py`. Chỉ bật sau E2. Không gộp thay backbone và cơ chế patch vào cùng phép so. |
| PR 7, P1 | Ba mức đọc, phản hồi theo claim, xuất nhất quán, tiếng Việt đầy đủ cho thông báo, trạng thái suy giảm khi mất nguồn. | Chạy kiểm tra trên trình duyệt, bàn phím, thiết bị hẹp và bản in. Thử với người đọc độc lập theo E4, E5. |
| PR 8, P2 | Patch cục bộ, đánh giá đa model, workflow nhiều tác nhân nếu cần, đánh giá giao thoa với predictor mới. | Chỉ mở rộng nếu có cải thiện định lượng trên câu hỏi định trước và không tăng lỗi khoa học. Nếu không, giữ phương án đơn giản. |

Sau PR 0 có thể tách nhánh sửa progress và nhánh sửa ref. Phép chiếu công khai là điều kiện để hợp nhất phần fallback, dossier và export. Routing và thử nghiệm nén reviewer có thể nghiên cứu độc lập trên fixture, không phải đợi một bản huấn luyện SMILESGNN mới.

**Triển khai an toàn.** Cấu hình triển khai phục vụ người dùng cần khai báo rõ policy và báo lỗi nếu không đáp ứng mức yêu cầu, thay vì rơi về `legacy` mà không ai nhận ra. Giữ version cũ làm đối chứng ngoại tuyến. Chạy renderer mới ở chế độ so sánh không phát ra người dùng, kiểm tra chênh lệch, sau đó mở giới hạn theo cấu hình. Nếu gặp sai nguồn, sai subject, sai phiên bản hoặc tái hiện lời bị giữ, dừng rollout và chuyển phần đó về text kèm số liệu có nguồn đã được phép. Không rollback sang cách hiển thị preview cũ.

### Rủi ro phải theo dõi

| Rủi ro | Tần suất quan sát hoặc khả năng | Tác động | Biện pháp chính |
|---|---|---|---|
| Thấy nháp trước khi bị bác | Có đường hiển thị trong 43/60 run D_on với draft bị bác; chưa đo hành vi đọc. | Cao | Tiến độ có kiểu; lọc cả dữ liệu lịch sử. |
| Liên kết sai bằng chứng | 20/39 narrative D_on trong replay, 0/45 D_off. | Cao | ID xuyên suốt; so khớp đích và đo độ phủ. |
| Đề xuất đọc như kết luận | 21/21 ca partial D_on khi nạp case vào Điều tra. | Cao | Public view chung; nhãn riêng cho bản lịch sử và đề xuất. |
| Gói reviewer nhỏ làm mất quan hệ ngữ nghĩa | Chưa biết; mới chứng minh phục hồi dữ liệu. | Cao | Review mù, tập ca đa nguồn, thử nghiệm không kém hơn. |
| Quá thận trọng làm mất giá trị sử dụng | D_on không chốt 29/60, vì nhiều lý do. | Cao | Tách thất bại sản phẩm với từ chối hợp lý; luôn giữ phần có thể công bố độc lập. |
| Thay model che khuất nguyên nhân thật | Có thể xảy ra nếu đổi đồng thời agent, predictor, prompt và nguồn. | Vừa đến cao | Khóa manifest, thay từng yếu tố rồi thử tương tác. |
| Tăng tải, lỗi nguồn hoặc quota dùng chung | Có dấu vết nguồn không truy cập được, chưa đo tải thật nhiều người. | Cao | Theo dõi hàng đợi, timeout theo nhánh, quota và phục hồi có giới hạn. |
| Nghiên cứu đánh giá quá lạc quan | Tập hERG đã biết, một backbone, ít cụm ở Study 2. | Cao | Holdout tách nguồn và thời gian, kiểm tra độc lập, người chấm mù và khoảng bất định. |

### Quyết định cuối

Giữ vòng điều tra hiện tại, giảm số việc buộc model tự làm và kiểm soát một kết quả công khai dùng chung. Trước khi thêm một agent mới, đội nên chứng minh được ba việc rất cụ thể: hỏi một số thì nhận đúng số ngay; khi nguồn mâu thuẫn, cảnh báo đúng vẫn còn dù phần diễn giải thất bại; và khi nhấp vào bất kỳ nhận định quan trọng nào, người đọc tới đúng bằng chứng của đúng phiên bản. Đó cũng là ba tình huống nên dùng để demo thay vì chọn một câu trả lời dài và đẹp nhất.
