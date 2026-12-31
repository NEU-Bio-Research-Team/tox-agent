# ToxAgent | Điều tra lượt nghiên cứu không có câu trả lời và thiết kế phân bổ công sức

Ngày 30/12/2026. Phạm vi: đường đi từ tin nhắn đến kết quả công bố của một câu hỏi
tài liệu chưa gắn phân tử. Đây là phân tích hành vi phần mềm, không phải kết luận
độc chất học. Bản thay đổi ở mã nguồn, chưa phải kết quả đo sau triển khai.

## Kết luận điều tra

Lượt chạy kết thúc sau 240,153 giây nhưng không công bố câu trả lời của model.
Cổng kiểm chứng đã làm đúng: không thể suy từ một nhan đề rằng nội dung tài liệu
không đề cập một hiện tượng. Sai sót xảy ra trước cổng: câu hỏi có nhiều nghĩa được
đưa thẳng vào luồng đầy đủ, ngân sách bị chi vào các truy vấn dàn trải, còn phần
có thể trả lời câu hỏi trong tài liệu chưa được đọc. Sửa câu chữ không thay thế
được việc đọc nguồn.

### Chuỗi sự kiện đã đối chiếu

| Bước | Dấu vết trong Postgres, đọc ở chế độ chỉ đọc | Ý nghĩa |
|---|---|---|
| Tiếp nhận | `research_phrase`, `subject_absent`, `subjectless_research`. Câu hỏi đầu trong `must_answer` có `needs=[]`. | Không phân biệt nhầm về biểu hiện, kết quả xét nghiệm hay nhận dạng mẫu. |
| Điều phối | `decision_support`, 26 công cụ, giới thiệu 6 skill, không đọc skill nào. Có 2 lần lập bước tiếp và 2 lần cập nhật hồ sơ. | Dùng cả phần dành cho phân tích một đối tượng dù chưa có đối tượng. |
| Tìm | 4/4 lượt tìm ngoài, thêm một lần tra kho nội bộ. Có 4 bản ghi Europe PMC, 5 bản ghi kho. Cả 4 bản ghi Europe PMC đều thiếu abstract nhưng có cờ `full_text_available`. | Được lưu và được phép dẫn không đồng nghĩa với liên quan hay đủ nội dung. Cờ sẵn có cũng chưa chứng minh tải được toàn văn. |
| Đọc | Hai lần mở cùng một mã tài liệu hội nghị, không có `read_evidence_text`. Một lần chọn trường `abstract` thay vì `abstract_or_excerpt`. | Lỗi tên trường có thật nhưng sửa tên không tạo được abstract vốn không tồn tại. |
| Kiểm định | Bản đầu bị từ chối vì `answer_placeholder_unknown` với `{{ev_chip}}`. Hai bản kế tiếp đều có một nhận định `partially_supported`, kể cả sau sửa. | Lỗi đầu là cấu trúc. Hai lần sau là thiếu căn cứ, không phải lỗi Markdown. |
| Kết thúc | 177 sự kiện, 16 lần gọi công cụ, 3 bản nháp, 2 ứng viên, 0 bản phát hành. `runs.status=completed`, `execution_outcome=budget_exhausted`, `knowledge_outcome=evidence_insufficient`, `review_status=blocked`, độ phủ 0/1. | Đụng trần tìm kiếm, không hết hạn 1.800 giây. `strict-reviewed-v2` không công bố ứng viên. Mở tab Phát hành không gây ra kết quả này. |
| Hiển thị | `partial_facts`, `confirmed_facts=[]`, `public_answer_id=null`. | Nhãn cũ báo đã công bố một phần dù không có dữ kiện nào. Trạng thái chạy, kiểm chứng và công bố phải được đọc riêng. |

### Thời gian và token

Đo từ `runs.created_at` đến `ended_at` (05:45:04,917 đến 05:49:05,070 UTC).
Tổng `duration_ms` của 16 công cụ là 9,992 giây, không phải 240 giây tìm kiếm.
Khoảng cách lớn nhất đáng chú ý là khoảng 117 giây từ lúc đọc lại bản ghi đến lúc
bắt đầu nộp bản sửa. Không có bằng chứng để quy toàn bộ phần còn lại cho mạng
hoặc một sự cố nhà cung cấp.

| Pha | Phản hồi model | Tổng token ghi nhận |
|---|---:|---:|
| Điều tra, gồm sửa định dạng | 14 | 361.475 |
| Kiểm chứng lần đầu | 2 | 3.308 |
| Sửa theo nhận xét | 3 | 24.744 |
| Kiểm chứng cuối | 2 | 3.294 |
| Tổng | 21 | 392.821 |

Tổng được cộng từ các dòng `runtime_usage_events` đã chuẩn hóa, `semantics=delta`,
nhóm theo `runtime_binding_id` và pha. Thành phần: 76.054 input mới, 301.696
cache read, 7.643 output, 7.428 reasoning. Vì 76,8% là đọc cache, không thể
nhân tổng này với đơn giá input mới. Chi phí do runtime ghi là 0,00642961 USD,
không phải hóa đơn. Model trên bản ghi là `qwen/qwen4-35b-a3b` qua OpenRouter.

Đối chiếu thời điểm kết thúc các công cụ nộp thành công với phản hồi cùng pha
cho thấy 4 phản hồi phát sinh sau khi đã có sản phẩm của pha, tổng 47.262 token.
Lần nộp sửa định dạng thuộc lượt điều tra, không phải một runtime binding khác.
Đây là chi phí lịch sử có thể tránh về mặt luồng, không phải số token cam kết
tiết kiệm trên mọi lượt mới.

## Luồng thay thế

1. **Xác định mục tiêu trước khi đặt chỗ chạy model.** Giữ các nhánh an toàn,
   ảnh, dự đoán, báo cáo và chọn đúng đối tượng. Tra cứu trường có sẵn vẫn dùng
   đường xác định nếu đủ điều kiện. Hỏi mở về nhầm lẫn nhưng chưa cho biết kiểu
   nhầm lẫn được hỏi lại bằng ngôn ngữ phiên. Không dò cả ba nghĩa theo mặc định.
2. **Tiếp tục đúng câu vừa hỏi.** Chỉ ghép lựa chọn ngắn với cặp tin nhắn ngay
   trước có mã `research_scope_missing`. Tin nhắn người dùng giữ nguyên. Chọn
   `1`, `2`, `3` hoặc `cả ba`. Lựa chọn cuối thêm ba yêu cầu riêng vào
   `must_answer`: từng hướng cần bằng chứng riêng hoặc nêu rõ khoảng trống.
3. **Tách quyền công cụ khỏi độ sâu.** Không có đối tượng: tối đa 5 công cụ
   (tìm tài liệu, tìm kiến thức nền, đọc bản ghi, đọc đoạn, nộp). Sửa chỉ có
   tối đa 3 (đọc bản ghi, đọc đoạn, nộp sửa). Không nhận quyền ghi hồ sơ, chạy
   predictor hay tự mở một vòng tìm kiếm khác trong pha sửa. Schema gửi model
   là phần cần thiết của schema gốc; validator phía server vẫn chạy.
4. **Theo dõi tiến triển thay vì đếm thao tác.** Tool trả số mã mới, số lượt còn
   lại, khả năng đọc trích đoạn, phép đo và trạng thái toàn văn. Nếu không có
   abstract cho truy vấn chủ đề dài, truy vấn xếp hạng Europe PMC dự phòng giữ
   khái niệm đầu và thay cách kết hợp từ bổ nghĩa. Nó thay truy vấn thứ hai
   có sẵn, không thêm truy vấn thứ ba. Trần tìm kiếm đếm lần gọi công cụ,
   không đếm HTTP. Sau 2 lượt liên tiếp không có mã mới (3 với luồng sâu),
   phải đọc thêm nội dung từ đầu mối cũ hoặc dừng. Từ chối do không tiến triển
   không tự động là hết ngân sách.
5. **Đọc rồi mới khẳng định.** Tên trường `abstract` được ánh xạ đúng. Trích
   đoạn của công cụ tìm web khi `page_read=false` chỉ là đầu mối. Lọc `contains`
   trên văn bản đã tải, trước phân trang, không thêm request tìm kiếm. Trích dẫn
   đoạn phải có locator đã trả trong chính lượt này. Không khớp bộ lọc không
   chứng minh hiện tượng vắng mặt.
6. **Giữ cổng kiểm chứng.** Nếu chỉ có nhan đề, yêu cầu bổ sung nội dung khi còn
   đường làm được; không cho viết lại phỏng đoán thành kết luận. Khi không còn
   nhận định hợp lệ, chỉ trả thống kê phạm vi đã tra, loại thiếu hụt và đề nghị
   thu hẹp câu hỏi hoặc cung cấp DOI. Khi hết bước trước lúc nộp, chỉ dùng
   thống kê nếu lượt còn hiệu lực, chưa bị hủy và chưa có ứng viên. Không phục
   hồi bản nháp bị chặn vào chat.
7. **Dừng đúng thời điểm.** Khi công cụ kết thúc trả `accepted=true`, không gọi
   model chỉ để tường thuật, không thực thi công cụ xếp sau trong cùng lô.
   Lần nộp bị từ chối vẫn có cơ hội sửa. Việc ghi nhận ứng viên chưa phải
   quyền phát hành.

### Trần cho câu hỏi tài liệu chưa gắn đối tượng

| Mức | Ví dụ về nhu cầu | Tìm ngoài | Đọc bản ghi | Đọc trang toàn văn | Request model điều tra | Giây điều tra | Giây sửa |
|---|---|---:|---:|---:|---:|---:|---:|
| `focused` | Định nghĩa, câu hỏi hẹp, câu trả lời ngắn | 2 | 3 | 1 | 8 | 90 | 45 |
| `standard` | Tra cứu nghiên cứu một chủ đề | 4 | 6 | 3 | 14 | 180 | 60 |
| `deep` | So sánh nghiên cứu, bất đồng, phản chứng, nhiều hướng | 6 | 12 | 6 | 26 | 420 | 90 |

Đây là trần, không phải số lượt bắt buộc. Từng pha kiểm chứng tối đa 3 request
model, pha sửa tối đa 4 request và không được chiếm phần thời gian tối thiểu
dành cho kiểm chứng cuối. Trần gọi công cụ thu thập lần lượt là 8/16/30 trước
khi áp dụng giới hạn vận hành. Preset v2 tính cả lượt nộp và giữ riêng 6 vị trí
trong tổng giới hạn. Giới hạn vận hành nhỏ hơn luôn thắng. Với đối tượng đã
gắn, luồng đọc có trần 6 request; yêu cầu nghiên cứu sâu có thể tăng phần ngân
sách bằng chứng mặc định nhưng không tự bật quyền mới.

Luồng sâu tìm bằng chứng cho từng ý và kiểm tra phản chứng. Nếu mới trích một
tài liệu, còn cơ hội và bản đầu chưa nêu giới hạn, yêu cầu kiểm tra thêm đúng
một lần. Ghép trùng theo DOI, PMID, PMCID hoặc URL. Nếu chỉ một bài đứng vững,
giữ phát hiện hẹp sau kiểm chứng, đánh dấu chưa kiểm chứng chéo, không tự nhận
đã giải quyết cả tổng quan. Hai mã bản ghi khác nhau không đảm bảo hai nghiên
cứu độc lập; hai bài khác nhau cũng không đảm bảo từng ý đã đủ bằng chứng.

## Đo ngoại tuyến và tiêu chí đưa lên môi trường phục vụ

Phép đo dùng `harness.prompt_budget`, cùng cách tuần tự hóa schema như manifest.
Mốc cũ lấy trực tiếp từ binding của lượt lỗi. Mốc mới dùng API cục bộ, SQLite
tạm, phiên tiếng Việt mới, bộ cung cấp giả có hỗ trợ toàn văn, không gọi LLM
thật. Các giá trị sau là **ước tính input lúc mở pha**, không phải tổng token
của một lượt đã chạy và không phải thời gian hồi đáp.

| Mốc | Kết quả |
|---|---|
| Lượt cũ, điều tra | 24.300 ước tính gồm 19.704 schema; provider ghi 19.247 input ở request đầu |
| Câu mơ hồ, bản sửa | 0 request model, 0 công cụ, 0 lần đặt chỗ hạn mức model |
| Sau chọn xét nghiệm | 4.669 ước tính, trong đó 3.069 schema của 5 công cụ |
| Sau chọn cả ba hướng | 4.956 ước tính, cùng bộ 5 công cụ |
| Câu định nghĩa ngắn | 4.632 ước tính, cùng bộ 5 công cụ |
| Riêng schema pha sửa | Từ 3.074 ước tính của 4 công cụ xuống 1.406 của 3 công cụ |

Phần schema điều tra giảm 84,4% theo bộ ước tính. Prompt sau khi làm rõ vẫn
cao hơn mục tiêu 2.500. Vì lịch sử và câu hỏi sau làm rõ khác đầu vào ban đầu,
không dùng các con số này để tuyên bố tốc độ hoặc giá thực tế đã giảm 80%.

### Kết quả kiểm chứng bản sửa

| Phạm vi | Kết quả cuối | Giới hạn |
|---|---|---|
| Control plane: unit, contract, P0, integration, E2E | 3.933 đạt, 6 bỏ qua, 13 cảnh báo | SQLite tạm. Năm test cần Postgres CI riêng, một test SciFact cần `sklearn` chưa có trong môi trường kiểm thử. |
| Thành phần giao diện | 21 đạt | Hai bộ `ReleaseBanner` và `StageLineage`. |
| Trình duyệt | 30 đạt | Chromium cục bộ với API giả, gồm gửi lựa chọn dưới dạng văn bản và đối chiếu chat với tab Phát hành ở 1.280 px và 375 px. Không phải kiểm thử website public. |
| Kiểm tra tĩnh | TypeScript, ESLint, Ruff và `git diff --check` đạt | ESLint và Ruff chạy trên các tệp mã đã sửa hoặc thêm. |

Các tổng trên không cộng lặp những lần chạy thử theo nhóm. Không gọi model
tính phí. Kiểm thử có kịch bản chứng minh luồng điều phối và các rào chắn,
không chứng minh model thật sẽ chọn được tài liệu phù hợp, nhận định đúng
hay phản hồi nhanh hơn trên mọi câu hỏi.

### Kiểm tra lại trước khi phục vụ

- Chạy từ `backend/control`, bỏ biến trỏ Postgres khi dùng fixture. Không trỏ
  test vào cơ sở dữ liệu đang phục vụ. Kiểm thử tích hợp Postgres cần DB CI riêng.

```sh
env -u TOXAGENT_TEST_DATABASE_URL -u TOXAGENT_REQUIRE_POSTGRES \
  PYTHONPATH=src:. .venv-test/bin/python -m pytest -q \
  tests/unit/test_research_effort.py tests/contract/test_in_process_adapter.py \
  tests/e2e/test_adaptive_research.py
```

- Kiểm tra `configuration_snapshot.effective_budget`, `goal_contract` và
  `runtime_manifest` nhất quán. Đối chiếu `tools/registry.py` với các schema
  gửi đi. Không có schema cho công cụ chưa đăng ký, kể cả đọc toàn văn.
- Trên môi trường thử nghiệm đã được cấp phép, chạy lại cùng bộ câu hỏi theo
  nhóm: tra cứu có sẵn, làm rõ, một nguồn đủ, nhiều nguồn bất đồng, chỉ có tiêu
  đề, lỗi nhà cung cấp. Giữ nguyên model và chính sách phát hành. Đo p50/p95
  thời gian, request, input mới, cache, output, reasoning, chi phí và số tài
  liệu có nội dung được trích. Đánh giá thủ công mức liên quan, từng ý còn mở
  và chất lượng phản chứng. Không lấy tỷ lệ phát hành đơn thuần làm điểm chất lượng.
- Chặn phát hành bản mới nếu ca làm rõ gọi model, nếu bản nháp bị bác lọt
  vào chat, nếu một bài đếm thành hai, hoặc nếu mô hình được cho phép khẳng
  định âm tính từ việc thiếu toàn văn. Tách lỗi nhà cung cấp khỏi kết quả rỗng.
- Chưa cần đổi schema DB. Triển khai cần dựng lại dịch vụ control và bản
  frontend tương ứng; không ghi đè kết quả lịch sử. Giữ bản image và bundle
  trước thay đổi để quay lui.
