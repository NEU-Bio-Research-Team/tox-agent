# ToxAgent | Kế hoạch tích hợp tri thức K1 đến K5

**Đề xuất ngày 31/12/2026, đối chiếu với `feat/answer-figures@5ffcf7b`.** ToxAgent đã có đường tìm tri thức. Việc cần làm trước là bảo đảm đoạn agent tìm thấy, đoạn reviewer đọc và đoạn người dùng mở lại là cùng một đoạn của đúng nguồn, đúng phiên bản và đúng hợp chất. Sau đó mới đưa dữ liệu đo có cấu trúc vào quy tắc hERG, cải thiện truy xuất song ngữ và mở quy trình nhập tài liệu. Không cần đổi framework, huấn luyện lại predictor hay dựng năm agent riêng.

**Mốc đầu tiên nên giao:** từ một câu hỏi, mở được abstract và Hình 2 của cùng một bài, không nhầm hai phần và không đếm thành hai nghiên cứu. Đồng thời, trên dữ liệu giả, đảo thứ tự hai phép đo trái chiều trong cùng bài không được làm đổi phán quyết. Hai bài kiểm tra này quyết định có nên mở rộng kho hay chưa.

Đây là kế hoạch sau M0–M3, không phải thông báo đã triển khai. [Sổ kiểm chứng kèm lệnh tái lập](../../internal/audit/agent-layer-2026-12-31/knowledge-retrieval.md) chứa số đo, câu hỏi Việt–Anh và mã thử. Các tên file backend viết ngắn dưới đây tính từ `backend/control/src/toxagent/`; `scripts/`, `evals/`, `tests/` và `migrations/` tính từ `backend/control/`. Những mục ghi “đề xuất” chưa phải API hiện hành.

Đi thẳng tới [K1 và K1R](#k1-và-k1r-đối-chiếu-phép-đo-herg) · [K2](#k2-tìm-nguyên-lý-và-ngoại-lệ-bằng-tiếng-việt-hoặc-tiếng-anh) · [K3](#k3-định-nghĩa-đúng-phép-thử-trước-khi-giải-thích) · [K4](#k4-tìm-đúng-hình-bảng-và-quyền-hiển-thị) · [K5](#k5-phân-biệt-kho-hướng-dẫn-với-hàng-chờ-nguồn-mới) · [Ca nghiệm thu](#ba-luồng-nghiệm-thu-xuyên-suốt) · [Chia PR](#lộ-trình-triển-khai-theo-pr) · [Điều kiện phát hành](#đánh-giá-và-điều-kiện-phát-hành)

## Quyết định cho từng nguồn

| Người dùng muốn biết | Nguồn ưu tiên | Agent đi đường nào? | Có thể làm đổi kết luận đối chiếu? |
|---|---|---|---|
| “Dữ liệu nào về chính mẫu này khác dự đoán?” | **K1R**, dữ kiện hERG từ ChEMBL. K1 chỉ dùng để thử. | Hiện tra `about_subject` để xem mô tả. Đích đến là lấy đầy đủ từng dòng hợp lệ vào `assess_prediction_standing`. | Chỉ qua quy tắc hERG và hàng đo đủ điều kiện. Không qua đoạn văn hay điểm xếp hạng. |
| “XAI, miền áp dụng hoặc nhiễu phép thử có ý nghĩa gì?” | **K2**, tài liệu phương pháp và nguyên lý. | `search_knowledge(principle)`, đọc đoạn gốc. Nếu có mẫu và thiếu phép đo, có thể nộp `submit_theory_brief`. | Không. Giải thích giới hạn hoặc giả thuyết, không xác nhận nhãn. |
| “NR-AR có phải NR-AR-LBD không?” | **K3**, định nghĩa và ánh xạ assay. | Tra phiếu task theo khóa trước, sau đó tìm giới hạn ở K2. Không để BM25 tự chọn assay. | Không. Chỉ mô tả phép thử và phạm vi, chưa có verdict cho Tox21. |
| “Mở đúng Hình 2 hoặc dòng trong Bảng 1.” | **K4**, hình, bảng và quyền sử dụng. | Phân giải tài liệu, nhãn, panel và `asset_ref`. Tách đọc caption khỏi quyền xem hay xuất tệp. | Không. Nếu một dòng chứa số đo, phải đi qua khâu thẩm định dữ kiện riêng. |
| “Hướng dẫn nào áp dụng? Tôi muốn thêm DOI hoặc PDF.” | **K5 đang có** là kho hướng dẫn. **K5 theo thiết kế** còn có hàng chờ tiếp nhận. | Hỏi hướng dẫn thì tra bản đã phát hành. Nộp tài liệu thì tạo đề xuất tách khỏi index, không đưa thẳng vào ngữ cảnh agent. | Không từ hướng dẫn hay đề xuất. Dữ kiện sau duyệt có thể được chuyển sang K1 theo đúng quy tắc. |
| “Chỉ đọc điểm, ngưỡng hoặc kết quả explainer lần này.” | Snapshot và K0, nằm ngoài năm gói cần triển khai. | Tra trường đã lưu; chỉ dùng K0 cho thông tin model đúng phiên bản. | Không truy xuất K1–K5 nếu không cần. |

Ba quyết định phải độc lập: **có đáng đọc, được phép dùng cho mệnh đề nào, có đủ điều kiện đối chiếu không**. Ví dụ một tổng quan không nhắc Y-04 có thể là nguồn tốt để giải thích phép thử nhưng không thể xác nhận một phép đo của Y-04. Cách tách này phù hợp với yêu cầu xét tính liên quan, độ tin cậy, nhất quán và phụ thuộc giữa các dòng bằng chứng của [EFSA](https://pmc.ncbi.nlm.nih.gov/articles/PMC7009893/), đồng thời phân biệt đánh giá model với đánh giá dự đoán cụ thể theo phạm vi của [OECD QAF](https://www.oecd.org/en/publications/q-sar-assessment-framework-guidance-for-the-regulatory-assessment-of-quantitative-structure-activity-relationship-models-and-predictions-second-edition_bbdac345-en.html).

## Hiện trạng và các lỗi phải xử lý trước

### Kho thực sự chứa gì?

| Gói tĩnh | Nguồn / đoạn | Hiện có | Thiếu để phục vụ đáng tin cậy |
|---|---:|---|---|
| K1 | 4 / 4 | Bốn hồ sơ giả, khóa `fixture:…`. | Tách khỏi bản phục vụ thật, kể cả trong danh mục và thống kê. |
| K1R | 96 / 166 | 31 cấu trúc, 135 đoạn theo cặp chất và tài liệu thuộc 65 mã tài liệu, 31 tóm tắt theo chất. | Không có một bản ghi máy đọc đầy đủ cho từng `activity_id`. Chưa phải 31 hồ sơ có bài gốc được người phụ trách đọc và duyệt. |
| K2 | 28 / 28 | 20 nguồn theo PMID, 8 theo arXiv. Tất cả là abstract hoặc phần trích abstract; 22 nguồn có `store_copy=link_only`. | Đoạn chứng minh đúng nguyên lý, ngoại lệ, quyền sử dụng và phê duyệt theo chủ đề. |
| K3 | 4 / 17 | 4 mô tả PubChem, 1 đoạn phương pháp, 12 ví dụ diễn giải sai do người dựng kho soạn. | Bản đồ task của đúng tập huấn luyện; tách lời gốc khỏi lời biên soạn. |
| K4 | 8 / 14 | 14 caption của 4 bài, 3 bản vẽ có tệp, 5 tài sản giả để thử từ chối. Tổng 22 tài sản. | Tra được nhãn và panel từ hội thoại, liên kết ổn định với đoạn dẫn, xét quyền lúc xuất. |
| K5 | 15 / 229 | 15/19 URL đã thu thập từ FDA, EMA, EPA và Tox21. Hai URL EFSA trả 429, NTP và OECD trả 403 trong nhật ký dựng kho. | Phiên bản, phạm vi áp dụng, độ đầy đủ của bản trích và hàng chờ DOI/URL/PDF. |

Có 458 đoạn tĩnh và 155 dòng nguồn, không phải 155 nghiên cứu độc lập. Cả sáu manifest đều `proposed`. K0 được tính riêng từ catalogue, không nằm trong các con số trên. Kiểm kê này dựa vào thư mục `knowledge/packs/`, không suy từ chỉ tiêu pilot trong `design-and-use-cases.md` hay trạng thái triển khai public.

### Điều đã tái lập

| Ưu tiên | Kết quả kiểm tra | Ảnh hưởng và điều kiện đóng |
|---|---|---|
| Chặn phát hành | Trong một phiên thử, tìm abstract K2 trước rồi caption K4 của [PMID 26811972](https://pmc.ncbi.nlm.nih.gov/articles/PMC4777217/) trả cùng `evidence_id`. Mở `figure:f2` nhận 0 đoạn, đọc record lại ra abstract. | Một bài có nhiều đơn vị dẫn. Mỗi hit phải mở đúng nội dung dù đảo thứ tự truy vấn; vẫn tính một bài. |
| Chặn phát hành | Khi ép đăng ký cả 458 đoạn trong cùng phiên SQLite, 380 ID được tạo; 64 hit K1R và 14 hit K4 trỏ tới `provider_record_id` khác đoạn yêu cầu. 16 nhóm chứa nhiều chủ thể. | Đây là phép thử khóa lưu trữ, không phải tỷ lệ sai trong sử dụng thực. Phải kiểm cả A → B → A trong cùng phiên. |
| Chặn phát hành | Chỉ 28/458 locator gốc qua `EvidenceSpanV2`. 430 còn lại gồm cả 4 fixture. `s02` tìm đúng trang nhưng một tiêu đề K5 dài 120 ký tự làm hỏng ghi cột 80 khi bật bộ kiểm tra độ dài của repo. | Vẫn có thể dẫn ở cấp record; chưa thể hứa dẫn đúng đoạn. Kiểm toàn bộ dữ liệu trước khi nạp, sau đó thử PostgreSQL thật trong CI. |
| Chặn phát hành | Cả 28 abstract K2 được lưu thành `full_text_retrieved`, mỗi record chỉ có một đoạn và `text_not_read=False`. | Tách “đã lưu một đoạn” khỏi “đã lấy toàn văn” và “lượt này đã đọc gì”. |
| Chặn K1 | Hai dòng giả cùng tài liệu và cùng chất, khác phía ngưỡng: `[A,B]` cho `corroborated`, `[B,A]` cho `defer`. | `domain/standing.py::_dedupe` giữ dòng đầu theo `(origin, molecule)`. Phải xử lý xung đột trước khi gộp. |
| Chặn chế độ chỉ nội bộ | Không cấu hình research provider, registry thử vẫn có `search_knowledge` nhưng thiếu `get_evidence_record` và `read_evidence_text`. Provider chỉ tìm kiếm chưa đủ để đọc đoạn đã lưu. | Đăng ký khả năng đọc dữ liệu cục bộ độc lập với khả năng gọi ra ngoài. |
| Chặn mở kho chưa duyệt | `_record_for` chuyển hit thành `accepted/contextual` kể cả khi `pack_approved=false`. Quy tắc `knowledge/uses.py::assess_use` chưa được gọi ở đường thực thi sản phẩm. | `accepted` không có nghĩa được chuyên gia duyệt. Kiểm chính sách bắt buộc ở server thay vì chỉ gửi metadata cho reviewer. |

Đợt kiểm tra lại đạt **275/275 test được chọn**; lần đầu có một lỗi khóa SQLite, chạy lại riêng và cả nhóm đều qua. Các tình huống trên là phép dò bổ sung ngoài bộ hồi quy đó. Chưa chạy model thật, PostgreSQL thật, UI thật hay đo chi phí triển khai trong đợt này.

### Triển khai đang đi qua đâu?

`api/app.py` khởi tạo `KnowledgeBase` qua `tools/bootstrap.py::_default_knowledge`. `knowledge/packs.py` nạp tệp và kiểm hash. `knowledge/retrieval.py` lọc theo mục đích, sau đó tính BM25 trên văn bản, topic và ghi chú phạm vi. Tiêu đề chưa nằm trong phần tính điểm. `topics` là giao khác rỗng với tập tag, không phải điều kiện AND giữa các trường. Hiện mặc định trả 5 đoạn và tool giới hạn 8.

`tools/definitions/knowledge.py` đưa các hit vào `application/investigation/knowledge_service.py::register_hits`. `domain/evidence.py` ưu tiên DOI, PMID, PMCID, CID, sau đó mới đến khóa của provider. Vì `evidence_records` có ràng buộc duy nhất theo phiên và khóa chống trùng, nhánh tái sử dụng có thể trả lại record của đoạn đầu tiên. Model view sau đó ghép ID cũ với locator mới. Chỉ tăng số lượng tài liệu, thêm vector search hay viết prompt chặt hơn đều không sửa được lỗi này.

## Kiến trúc đích

### Một investigator, hai vòng xử lý

Giữ runtime Pydantic AI chạy trong tiến trình, `ToolRunner`, profile, ngân sách, reviewer tách ngữ cảnh và cổng phát hành hiện có. Không cần thêm một model để chọn K1, K2, K3, K4 hay K5. Server xác định loại dữ kiện được phép lấy dựa trên câu hỏi, snapshot và quyền; investigator chọn nội dung cần đọc tiếp trong phạm vi đó.

```text
VÒNG XÂY KHO, không chạy trong một lượt chat
Nguồn chính thức / đề xuất K5
  → kiểm quyền lấy và lưu → bản gốc được phép + phiên bản
  → tách hàng đo / đoạn / phiếu assay / hình → kiểm tra tự động
  → người phụ trách duyệt đúng phạm vi → bản phát hành có hash
  → index định danh K1R, K3, K4 + chỉ mục từ khóa K2, K3, K5

VÒNG TRẢ LỜI
Câu hỏi + subject binding + snapshot + DataScope + ngân sách
  ├─ chỉ hỏi trường có sẵn → lookup → số và đường dẫn gốc
  └─ cần nghiên cứu → goal_contract → nhu cầu bằng chứng
       ├─ đúng mẫu → K1R và provider được phép → standing hERG
       ├─ định nghĩa → K3 theo khóa → K2 theo câu hỏi
       ├─ hướng dẫn → K5 theo cơ quan, phiên bản và mốc thời gian
       └─ minh họa → K4 theo bài, hình, panel và quyền
     → đọc đúng đơn vị → kiểm phạm vi claim → reviewer → release
     → chat, thẻ nguồn, hồ sơ, hình và bản xuất cùng một revision
```

| Thành phần | Model và công cụ | Đầu vào → đầu ra | Khi thiếu hoặc lỗi |
|---|---|---|---|
| Admission và router | Không model; lookup, `investigation_router`, `goal_contract` | Câu hỏi và subject đã khóa → danh sách việc phải trả lời, hành động được cấp | Hỏi rõ mẫu, task hoặc phiên bản nếu lựa chọn đó làm thay đổi câu trả lời. |
| Investigator | Model vận hành hiện có; tool đúng profile | Nghĩa vụ chưa đáp ứng → đọc nguồn, đề xuất claim, có thể nộp theory brief | Không có căn cứ thì thu hẹp câu trả lời; không mở kênh mới để lách giới hạn. |
| Dịch vụ tri thức và quy tắc | Không model; index cục bộ, adapter nguồn, `standing`, `assess_use` | Yêu cầu có kiểu → hit, biên nhận đọc, lý do được dùng hoặc bị loại | Bảo toàn trạng thái từng nguồn; không suy âm tính từ lỗi. |
| Reviewer và release | Reviewer độc lập chỉ nhận bundle server; cổng phát hành bằng code | Claim, đoạn đã đọc, giới hạn → kết quả kiểm chứng theo claim | Một vòng sửa có giới hạn. Chỉ công bố phần đạt; không kể lại bản bị giữ. |
| Curator | Người phụ trách khoa học và quyền dữ liệu | Đề xuất → duyệt, yêu cầu sửa, giới hạn hoặc thu hồi | Không tự duyệt bằng LLM; quá hạn không tự chuyển trạng thái. |

### Cách agent chọn đường đi

1. **Khóa mục tiêu trước khi tìm.** Lấy `analysis_id`, `subject_ref`, endpoint, task, model release và revision từ binding. Với screening, đối chiếu ligand và target như `application/investigation/assay_subject.py`. Khi không xác định được chủ thể, không dùng tên tự do để tạo khóa; nếu chỉ hỏi lý thuyết thì không cần buộc chọn mẫu.
2. **Tách câu hỏi thành loại dữ kiện.** Một câu có thể cần `model_fact`, `measurement`, `assay_definition`, `principle`, `guidance` hoặc `asset`. Gắn từng nhu cầu với một mục `must_answer`. “Tìm phản chứng” thay đổi yêu cầu bao phủ, không thay đổi chuẩn nhận bằng chứng.
3. **Tra khóa trước, xếp hạng sau.** ID hoạt tính, task, DOI, AID, PMID, tên hình hoặc mục hướng dẫn đã xác định thì tra chính xác. Thu hẹp phạm vi theo quyền, trạng thái, phiên bản và task trước khi chấm điểm. Chỉ chạy song song các nhánh độc lập và được phép.
4. **Đọc có mục đích.** Trả danh sách ngắn có ID, nhãn loại, quyền, lý do khớp và độ sâu, không đổ toàn bộ tài liệu vào prompt. Chỉ tính đã đọc khi server đã chuyển nội dung phù hợp trong chính lượt này. Không dùng metadata, gợi ý web, tiêu đề hoặc ghi chú giải thích như câu trích gốc.
5. **Dừng theo phần còn thiếu.** Nếu có đủ dữ kiện phù hợp thì nộp ngay. Nếu thiếu đúng một mảnh và còn ngân sách, đổi tiêu chí tìm đúng mảnh đó hoặc mở đoạn của nguồn đã có. Nếu không thể lấy thêm, nêu phạm vi đã xem, lý do còn thiếu và điều gì có thể thay đổi nhận định.

Giữ đường `decision_support_read` không tìm kiếm. Với `decision_support_literature` không gắn mẫu, tiếp tục dùng tối đa năm tool và `purpose=principle` trong schema rút gọn; server cũng phải từ chối `about_subject` khi không được cấp. Khi gắn mẫu và cần đối chiếu hoặc lập giả thuyết, dùng `decision_support`. Không đưa quyền tìm, nộp tài liệu hay gọi predictor vào pha sửa. `report_build` không tự động có `search_knowledge`: nếu cần báo cáo, tái dùng các ref đã phát hành trước, không tự tạo một lượt điều tra ngầm.

### Giới hạn công sức và bộ nhớ

- **Đường ngắn**: tra điểm hoặc sửa hiển thị thuần túy bằng code. Với câu hỏi định nghĩa, ưu tiên một phiếu đúng khóa hoặc một lượt tìm cục bộ và một đến hai đoạn đọc, không bắt buộc gọi nguồn ngoài.
- **Đường nghiên cứu**: duy trì các mức `focused/standard/deep` trong `application/investigation/effort.py`. Đối với câu không gắn mẫu, trần tìm ngoài / đọc record / đọc trang lần lượt là 2/3/1, 4/6/3, 6/12/6 trước các giới hạn khác. Không áp máy móc bảng này cho ca đã gắn mẫu.
- **Chống tìm lặp**: đề xuất thêm trần tìm cục bộ 1/2/3 theo mức công sức, luôn nằm trong tổng budget. Tính tiến triển theo nguồn hoặc đoạn mới có ích cho nghĩa vụ đang mở, không theo số hit. Khi hai lần không thêm gì, ba lần với deep, chỉ đọc sâu nguồn cũ hoặc dừng. Không tự gọi lại sau khi tool nộp đã chấp nhận.
- **Bộ nhớ**: trong lượt giữ ID, phạm vi và các đoạn ngắn. Trong phiên giữ biên nhận, record, observation, claim, các revision và what-if tạm. Kho dài hạn chỉ có nguồn đủ quyền đã phát hành; lời agent, giả thuyết cũ và nhận xét cá nhân không được biến thành bài báo.
- **Phân quyền**: `DataScope.external_search` hiện không chứng minh nội dung ở lại máy. Cần quyết định riêng cho provider, LLM, reviewer, embedding, hình và log. Nếu không được chuyển nội dung tới model từ xa mà không có model phù hợp, chỉ thực hiện phần tra cứu và trình bày xác định thực sự chạy cục bộ, nói rõ phần bị giới hạn.

## Hợp đồng dùng chung phải sửa đầu tiên

### Tách tài liệu, phiên bản, đơn vị trích dẫn và thí nghiệm

| Khóa đề xuất | Đại diện cho | Công dụng |
|---|---|---|
| `work_id` | Một công trình hoặc hướng dẫn gốc, với tập alias DOI, PMID, PMCID, mã tài liệu ChEMBL, mã cơ quan | Đếm tài liệu, lần ngược nguồn, gom bản in lại và cảnh báo thu hồi. Không xác nhận thí nghiệm độc lập. |
| `source_version_id` | Đúng bản phát hành, nguồn phân phối, ngày hiệu lực và dấu vân tay nội dung | Đọc lại lịch sử, lọc theo thời điểm, không âm thầm đổi PDF khi URL giữ nguyên. |
| `unit_id` | Đơn vị có thể dẫn: một đoạn, một hàng, một caption, một ô, một phiên bản phiếu | Khóa bất biến trên phiên bản, loại, vị trí gốc, chủ thể nếu có và hash nội dung. Không gộp một abstract với một caption. |
| `observation_group_id` | Thí nghiệm hoặc nhóm dữ liệu có thể phụ thuộc nhau | Xử lý lặp, bất đồng và what-if. Không suy rằng hai bài khác DOI luôn độc lập. |
| `evidence_id` | Biên bản của phiên cho một đơn vị đã lấy | Tương thích `citation_ids` và kiểm quyền phiên. Cùng đơn vị và phiên bản, cùng phiên thì trả cùng ID; phiên khác không dùng lại ID. |

Dùng các quan hệ có kiểu `derived_from`, `revision_of`, `quotes`, `reports_observation`, `supersedes`, `retracted_by` thay vì đồ thị suy diễn tự do. Đây là cách ánh xạ thực dụng từ các quan hệ dẫn xuất, nguồn sơ cấp và phiên bản của [W3C PROV-O](https://www.w3.org/TR/prov-o/), không yêu cầu triển khai RDF hoặc cơ sở dữ liệu đồ thị.

**Quyết định triển khai:** chọn một `evidence_id` cho mỗi đơn vị tri thức trong một phiên, vì record hiện giữ một bộ `knowledge.kind`, quyền, chủ thể và giới hạn. Một record dùng cho cả bài có thể chứa nhiều đoạn về các chất khác nhau, khi đó phải viết lại toàn bộ kiểm tra phạm vi theo đoạn. Với lựa chọn này, vẫn gom theo `work_id` khi tính độ phủ và theo `observation_group_id` khi đánh giá dữ kiện. Không dùng số `evidence_id` làm số nguồn độc lập.

1. **Chống trùng đúng cấp.** Chỉ với record tri thức v2, tạo `dedupe_key=kp2:<unit_digest>` bằng hàm xác định của miền dữ liệu, bản nguồn, đơn vị và phạm vi áp dụng. Giữ DOI/PMID thật trong identifier. Không sửa toàn bộ provider ngoài sang khóa đoạn, không xóa DOI để “sửa nhanh”. Kiểm cả đường pre-check, `add_if_absent`, mapping SQL và khi có hai yêu cầu đồng thời. Nếu ID cũ trả về không khớp đơn vị, không trả hit đó như đã đọc.
2. **Tách khóa máy khỏi chữ hiển thị.** Dùng locator chuẩn `kp:v1:<32 ký tự hex>` tạo từ định danh đơn vị, kiểm va chạm lúc build. Lưu riêng `source_locator` tự nhiên và nhãn hiển thị đầy đủ. Giữ ngữ pháp JATS cũ, thêm một nhánh hẹp cho `kp` vào `EvidenceSpanV2`, repair, bộ kiểm benchmark và UI. Không nhận chuỗi tùy ý, không cắt tiêu đề để làm khóa.
3. **Giữ đúng độ sâu.** Tách `source_access` (ví dụ `abstract_only`, `full_text_available`), `unit_kind` (ví dụ `excerpt`, `table_row`, `caption`) và `read_basis` theo lượt. Bổ sung trạng thái lưu đoạn cục bộ không đồng nghĩa toàn văn; cho phép đọc đoạn đó mà vẫn giữ cảnh báo toàn văn chưa đọc. Bảo toàn `truncated` và `omitted` thực. Không nạp record tóm tắt vào cache toàn văn của bản ngoài.
4. **Kiểm đường đọc.** Đăng ký hai handler đọc record và đọc đoạn đã giữ ngay cả khi tắt tìm bên ngoài. Chỉ thực hiện fetch nếu được cấp quyền và có provider thích hợp. `get_evidence_record(fields=["title"])` không phải đã đọc nội dung. Mọi `evidence_spans` phải khớp `run_id + evidence_id + locator` đã hiển thị, kể cả đường gắn mẫu và pha sửa. Áp điều kiện tương tự cho nguyên lý trong theory brief.
5. **Giới hạn sử dụng bằng code.** Ánh xạ loại claim sang `ClaimType`. Với mỗi nguồn, lấy giao giữa quyền loại đoạn, quyền người duyệt cấp, phiên bản, subject, endpoint/task, quyền người xem và hành động. Gọi `assess_use` ở lúc gắn claim, lập brief và dựng bundle. Không tin `allowed_claims` do model gửi. Nếu chưa phân loại được thì không cho dùng làm chứng cứ trực tiếp. Giữ reviewer để xét ý nghĩa, không dùng reviewer thay cổng quyền.
6. **Giữ lịch sử.** Không đổi khóa hoặc nội dung của câu trả lời cũ. Gắn `legacy_unverified` cho ánh xạ không chứng minh lại được; muốn dùng ở lượt mới phải truy xuất lại. Thêm đường kiểm tra nguồn bị thay thế trước khi đọc, trích và phát hành. Mở thẻ lịch sử phải hiện đúng revision và cảnh báo hiện hành trong phạm vi được phép.

### Công cụ và dữ liệu trả về

Giữ giao diện LLM hiện có ở vòng đầu. `search_knowledge` nhận `purpose`, `query`, `topics` tùy chọn và `limit`; không giao cho model quyền tự chọn dự án, SMILES, hạn mức, ngày phê duyệt hoặc URL. Những chữ ký sau là giao diện nội bộ đề xuất, không phải năm công cụ mới đưa vào prompt.

```python
def plan_knowledge(goal: GoalContractV1, binding: Binding, scope: DataScope) -> QueryPlan:
    """Tách nghĩa vụ thành nhu cầu có khóa, mục đích, kênh và ngân sách."""

def find_units(plan: QueryPlan, snapshot: KnowledgeRelease) -> SearchReceipt:
    """Lọc quyền, định danh và phiên bản trước khi tìm từ khóa hoặc hợp hạng."""

def read_unit(ctx: ToolContext, evidence_id: str, locator: str) -> ReadReceipt:
    """Đọc đơn vị thuộc phiên, ghi lại nội dung và phạm vi đã hiển thị."""

def collect_measurements(subject: SubjectKey, policy: EndpointPolicy) -> MeasurementSet:
    """Trả đủ hàng được phép, hàng bị loại, nguồn gốc và độ đầy đủ, không top-k."""

def resolve_asset(work: WorkRef, label: str, panel: str | None, action: str) -> AssetDecision:
    """Phân giải hình theo đúng bài và áp quyền tại thời điểm sử dụng."""
```

Ví dụ bản rút gọn của một kết quả sau khi thiết kế mới được triển khai. ID trong dấu ngoặc là chỗ giữ chỗ; các giá trị này do server cấp. Ví dụ dùng hình có thật của [nghiên cứu Tox21 10K](https://pmc.ncbi.nlm.nih.gov/articles/PMC4777217/), không phải log của một câu trả lời đã phát hành.

```json
{
  "pack_id": "K4",
  "release": "<release_digest>",
  "work_id": "doi:10.1038/ncomms10425",
  "source_version_id": "<source_version_id>",
  "unit_id": "<unit_id>",
  "evidence_id": "<session_evidence_id>",
  "locator": "kp:v1:<32hex>",
  "source_locator": "figure:f2",
  "unit_kind": "caption",
  "asset_ref": "K4:PMID26811972:f2",
  "display": "link_only",
  "pack_approved": false,
  "scientific_use": "preview_only",
  "can_set_verdict": false
}
```

Biên nhận tìm kiếm cần có `purpose`, nhu cầu, tập phiên bản, bộ lọc đã áp dụng, số ứng viên phù hợp, mức cắt, số tài liệu khác nhau và lý do rỗng. Bảo toàn bốn trạng thái `found / empty / unavailable / not_run` của standing; thêm `reason_code` để phân biệt `scope_denied`, `no_subject`, `unmapped_task`, `unapproved_only`, `not_in_release`, `provider_error` và `budget_exhausted`. Không tiết lộ ngay cả số lượng hay tên tài liệu ngoài quyền. `empty` chỉ dùng sau khi đã tra được phạm vi hợp lệ; `partial` là cờ độ đầy đủ riêng.

### Chế độ phục vụ và quyền

| Chế độ đề xuất | Dữ liệu được thấy | Có thể dùng để làm gì? |
|---|---|---|
| Test | Fixture và bản đóng băng theo test | Kiểm tra hành vi, cấm dùng làm nguồn thực. |
| Pilot có kiểm soát | Gói đề xuất có quyền truy cập, có nhãn rõ; không dùng dữ liệu giả ngoài màn demo riêng | Xem trước, đánh giá nội bộ. Không đổi verdict từ gói chưa duyệt, không tự phát hành. |
| Phục vụ chính thức | Chỉ bản phát hành đã duyệt cho đúng mục đích và hành động | Dẫn đúng phần được phép. Nếu chưa có gói đủ điều kiện, giữ chức năng snapshot và các provider độc lập đã được cấp quyền, báo thiếu tri thức cục bộ. |

Không lật trạng thái cả kho hiện tại sang `approved` để tránh kết quả rỗng. Duyệt một tập con nhỏ, đóng gói thành release riêng, tách fixture hỗn hợp ở K4; dùng một chính sách thống nhất cho search, đọc, asset, API, log, reviewer và export. `content_sha256` hiện kiểm ba tệp dữ liệu và tệp tài sản, không chứng thực người duyệt. Bản phát hành mới phải ràng buộc thêm quyết định duyệt, người chịu trách nhiệm, quyền, phiên bản parser, từ điển, chính sách, mốc hiệu lực và nhật ký nguồn liên quan.

Riêng nội dung ngoài, đánh dấu là dữ liệu không phải chỉ thị cả ở snippet tìm kiếm và khi đọc. Hạn chế quyền `read / store_copy / quote / show_figure / reexport` hiện có chưa nói hết quyền lập chỉ mục, tạo embedding, gửi model ngoài hoặc giao cho dự án khác. Bổ sung từng hành động và mặc định không thực hiện khi chưa xác minh. Giới hạn 400 ký tự trong bộ nạp là quy ước kỹ thuật, không phải giấy phép chung cho việc trích hoặc lưu.

## K1 và K1R: đối chiếu phép đo hERG

### Nguồn nào trả lời câu hỏi nào?

- **K1**: giữ nguyên bộ giả X-17 và các ca biên làm fixture. Không tạo liên kết từ một tên do người dùng gõ đến khóa `fixture:`. Tách dữ liệu test khỏi release thật thay vì thay tên K1R thành K1 rồi làm hỏng các ref cũ.
- **K1R**: giữ các đoạn hiện tại để tìm hiểu tài liệu. `about_subject` đang so chính xác `smiles:<canonical_smiles>` lấy từ analysis; không phải tìm theo tên, alias hay độ tương tự. Trường `direct_measurement` trên một đoạn chỉ mô tả nội dung. `_record_for` vẫn đánh giá nó là `contextual`, không có giá trị máy đọc để tự quyết định standing.
- **ChEMBL**: làm nguồn dữ kiện cấu trúc. Dùng tài nguyên activity, assay, document, molecule, target và status để khóa phiên bản, kiểm ngữ cảnh và phân trang theo `page_meta.next` theo [tài liệu ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services). Lưu attribution và điều kiện tái phân phối phần dữ liệu dẫn xuất theo [điều khoản ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/general-questions), không gộp giấy phép dữ liệu vào giấy phép mã nguồn.
- **PubChem, openFDA và bài gốc**: PubChem hỗ trợ danh tính; cảnh báo QT trên nhãn là bối cảnh. Bài gốc có thể xác minh ý nghĩa và xuất xứ của phép đo, không phải phiếu bầu thứ hai cho chính hàng ChEMBL. Giữ các nấc `measured_here / recorded_here / measured_nearby / mechanism` trong ADR 0017.

### Xây kho và điều kiện chấp nhận

`scripts/build_knowledge_seed.py::build_k1r` hiện chọn tối đa tám tài liệu mỗi chất, trình bày tối đa năm cặp quan hệ và giá trị trong một đoạn, kèm mô tả assay phổ biến nhất của tài liệu. Cách này tiện cho người đọc nhưng có thể mất quan hệ giữa từng số và assay. **Không bóc số ngược từ 135 đoạn cũ.** Thu lại hàng gốc từ snapshot hợp lệ hoặc bản tải có phiên bản; nếu thiếu, để trạng thái chưa có dữ liệu cấu trúc.

1. **Nhập một hàng cho mỗi hoạt tính.** Đề xuất `measurements.jsonl` hoặc bảng tương đương, thêm vào hash của release. Giữ ID bản phát hành, `activity_id`, molecule và parent, khóa cấu trúc và phiên bản chuẩn hóa, target, loài, assay, readout, quan hệ, giá trị và đơn vị gốc lẫn chuẩn hóa, tài liệu, DOI/PMID, locator và cờ chất lượng. Lưu cả lý do loại. Không mặc định dấu quan hệ bị thiếu là dấu bằng.
2. **So danh tính bằng chứng và danh tính dự đoán.** Lưu `exact_structure / same_parent / analogue / ambiguous`. K1R hiện dùng cấu trúc chính xác, còn đường ChEMBL trực tuyến so parent. Không lặng lẽ đồng nhất hai chính sách. Mặc định gói mới chỉ cho ứng viên exact; cùng parent nhưng khác dạng cần chính sách riêng được khoa học duyệt, có phiên bản và lý do. Không tự bỏ stereo hoặc gộp chất chỉ trùng tên.
3. **Áp cùng một chuẩn cho dữ kiện thuận và nghịch.** Dùng `EvidenceScope.compare(measurement=True)` và `NumericConstraint`. Chỉ xét đối tượng đã xác nhận, hERG ở người, `CHEMBL240`, IC50, đơn vị quy đổi được và điều kiện phương pháp đủ theo policy. Bản ghi Ki, AC50, phần trăm ức chế, nhãn lâm sàng hay chất gần giống không thay thế IC50. Giữ riêng `data_validity_comment` và `potential_duplicate` để người phụ trách xem lại, theo [hướng dẫn ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/chembl-data-questions) và [nghiên cứu về chất lượng dữ liệu của Papadatos và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC4607714/).
4. **Tách hai loại ngưỡng.** Ngưỡng trên điểm predictor lấy từ snapshot. Quy ước nhãn hERG trong `standing_assessment.py` là IC50 dưới 10 µM; [TDC, mục hERG Karim](https://tdcommons.ai/single_pred_tasks/tox/) cũng phân lớp dưới 10 và từ 10 trở lên. TDC mô tả nguồn tích hợp, không chứng minh mọi hàng đến từ cùng phương pháp; xem thêm [Karim và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC8365955/). Muốn yêu cầu phương pháp cụ thể phải có trường và quy tắc kiểm tra được, không suy ra từ tên dataset. Không gọi đây là ngưỡng an toàn lâm sàng.
5. **Gộp bản sao, không gộp kết quả trái nhau.** Liên kết `activity_id` giữa bản cục bộ và trực tuyến, đối chiếu tài liệu với PMID/DOI. Chỉ bỏ bản sao có bằng chứng là cùng phép đo; giữ các hàng khác assay, điều kiện hoặc giá trị. Nếu hai hàng cùng bài, đều đủ chuẩn mà khác phía ngưỡng, giữ cả hai, đánh dấu xung đột trong nguồn và trả `undetermined`. Nếu chưa rõ quan hệ phụ thuộc, không báo số “nghiên cứu độc lập” như một sự thật.
6. **Chặn kết luận khi chưa biết độ đầy đủ.** Đếm hàng đã nhận so với tổng và đánh dấu `partial` nếu bị cắt trang, hết ngân sách hoặc chỉ có tập minh họa. Có thể thông báo phát hiện trong phần đã xem, không gọi đó là đã rà soát toàn bộ. Không dùng việc thiếu một hàng trong K1R để nói chưa có nghiên cứu trên thế giới.

### Đường truy xuất của agent

Hiện có thể gọi `search_knowledge({"purpose":"about_subject","query":"hERG IC50 reported"})` để biết kho đang giữ những gì. Nếu cần đánh giá, agent gọi `assess_prediction_standing({})` khi capability tồn tại. Tool tự lấy snapshot, không nhận điểm, cấu trúc hay ngưỡng do model tự điền. Không dùng `transcribed` để biến đoạn K1R thành phép đo trực tiếp.

Đề xuất thêm bộ đọc `LocalHergSnapshot` phía sau `AssessStanding`, không thêm tool thứ hai để ra phán quyết. Tách phần nạp cục bộ khỏi nhánh gọi ra ngoài: hiện `AssessStanding.execute` từ chối cả luồng khi cấm tìm ngoài và registry chỉ đăng ký tool khi có bộ provider tương ứng. Sau thay đổi, local chỉ hoạt động với release đủ điều kiện; nhánh ngoài vẫn kiểm quyền trước khi phân giải danh tính hay gọi mạng. Dữ liệu ngoài và local dùng chung bộ chuẩn hóa, ID xuất xứ và `standing.conclude`. Không mở quyền mới chỉ vì local thiếu kết quả.

| Ca phải qua | Kết quả bắt buộc |
|---|---|
| Cùng hướng, trái hướng, hoặc hai quan sát đủ chuẩn khác hướng | `corroborated`, `defer` hoặc `undetermined`. Không sửa nhãn gốc. |
| Giá trị bằng ngưỡng, dấu bất đẳng thức, giới hạn cắt qua ngưỡng | Giữ nguyên toán tử; chỉ kết luận nếu miền giá trị cho phép nằm hẳn về một phía. |
| Hai hàng cùng bài nhưng khác kết quả; đảo thứ tự; lặp nguyên hàng; thay đổi top-k hiển thị | Verdict bất biến theo thứ tự và top-k, giữ bất đồng thật, bản sao không nhân trọng số. |
| Bỏ D1 ở what-if, D1 xuất hiện trong bài và database | Bỏ toàn bộ bản sao liên quan theo phạm vi thao tác; khôi phục trả đúng revision và điểm gốc. |
| Chỉ trùng tên, khác đồng phân, khác task, dịch vụ lỗi, không cho gửi ra ngoài | Không tự nhận là cùng mẫu, không thay bằng chất gần giống, không gửi yêu cầu bị cấm. |

Đích pilot là ít nhất 30 hồ sơ có hàng gốc và tài liệu truy nguyên được, không phải “31 khóa là xong”. Khoa học và dữ liệu cùng chịu trách nhiệm; duyệt lại khi release ChEMBL hoặc policy đổi. Trước khi cho local ảnh hưởng kết luận, so song song không phát hành với đường hiện tại và giải thích từng khác biệt.

## K2: tìm nguyên lý và ngoại lệ bằng tiếng Việt hoặc tiếng Anh

### Chọn tài liệu theo khoảng trống

| Nhu cầu | Hạt nhân nên duyệt trước | Không suy rộng thành |
|---|---|---|
| Chất lượng tín hiệu Tox21, NR-AR | [Hsieh và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC4568956/) về nhiễu trong phân tích Tox21; [Kleinstreuer và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC5396026/) về phân biệt hoạt tính AR với nhiễu bằng nhiều phép thử. | “Y-04 gây nhiễu” hoặc “Y-04 có hoạt tính thật”. |
| Phạm vi QSAR và suy từ chất khác | [OECD QAF](https://www.oecd.org/en/publications/q-sar-assessment-framework-guidance-for-the-regulatory-assessment-of-quantitative-structure-activity-relationship-models-and-predictions-second-edition_bbdac345-en.html) và [OECD về grouping, read-across](https://www.oecd.org/en/publications/guidance-on-grouping-of-chemicals-third-edition_b254a158-en.html). | Một đánh giá OOD hoặc kết quả của chất đang xét khi chưa có chẩn đoán. |
| Độ tin cậy của điểm và bản đồ XAI | [Guo và cộng sự](https://proceedings.mlr.press/v70/guo17a) về hiệu chuẩn; [Adebayo và cộng sự](https://proceedings.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf) về giới hạn của kiểm tra saliency bằng mắt. | Kết quả calibration hay độ trung thực của model ToxAgent cụ thể. Muốn nói về bản đang chạy, quay về K0 và hồ sơ đánh giá đúng phiên bản. |
| Ý nghĩa của hERG, QT và các bằng chứng khác | Nối nguyên lý với bản hướng dẫn [ICH E14/S7B do FDA công bố](https://www.fda.gov/media/161198/download). | Phán quyết lâm sàng từ duy nhất một nhãn in vitro. |

Đây là danh sách ưu tiên rà soát, không khẳng định toàn văn các nguồn trên đã nằm trong K2. Giữ mục tiêu khoảng 25 tài liệu thực sự hữu ích đã được duyệt; ưu tiên chủ đề mà agent trả sai, thiếu đoạn giải thích hoặc chưa có nguồn đối trọng. Không bổ sung một bài chỉ vì được trích nhiều.

### Từ tài liệu đến đoạn có thể dẫn

1. **Khám phá và chuẩn hóa.** Dùng adapter Europe PMC hiện có cho tra cứu theo PMID/DOI và metadata theo [Europe PMC REST](https://europepmc.org/RestfulWebService). Lưu phiên bản và quan hệ preprint với bài xuất bản, không đếm hai bản là hai nghiên cứu. Nếu dùng [OpenAlex](https://help.openalex.org/data/works/) để lần nguồn, coi các địa điểm lưu là vị trí của công trình, không phải bằng chứng mới.
2. **Chỉ lấy nội dung được phép.** Ưu tiên XML được cấp quyền; có thể tái dùng `research/fulltext.py::parse_jats` cho section và hàng bảng, giữ thông tin bị cắt. [Europe PMC](https://europepmc.org/downloads/openaccess) lưu ý điều khoản khác nhau theo bài; [PMC](https://pmc.ncbi.nlm.nih.gov/tools/textmining/) chỉ định các kênh cho lấy dữ liệu tự động. Quản lý quyền riêng cho abstract, phần thân, hình, phụ lục và từng hành động. Chưa rõ quyền thì dừng ở metadata và liên kết được phép.
3. **Tách nội dung và biên tập.** Mỗi phiếu có `principle_id, topic, applies_if, exceptions, forbidden_inference, quotes[], reviewer, reviewed_on`. `quotes[]` là ref tới đoạn nguyên bản; câu diễn giải của curator và bản dịch không giả làm câu của tác giả. Tách theo mục hoặc ý, không cắt mất câu phủ định, mẫu số, điều kiện hoặc chú thích.
4. **Tái dùng đầu vào đang chuẩn bị.** `scripts/harvest_springer.py` đang là script ngoài commit ở checkout đã xem, không phải pipeline đang phục vụ. Nếu tiếp tục dùng, đưa danh sách ứng viên và metadata vào K5 intake. Không tự index thư mục PDF riêng, không đưa bản restricted vào git hay gửi sang model. Kiểm theo [hướng dẫn khai thác văn bản Springer Nature](https://www.springernature.com/gp/researchers/text-and-data-mining) và [chính sách quyền TDM/AI](https://dev.springernature.com/tdm-reservation-policy/) trước khi chọn cách xử lý.

### Xếp hạng và trả lời

Giữ BM25 làm đối chứng. [BEIR](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html) cho thấy đây là baseline mạnh trong thử nghiệm truy xuất ngoài miền, không phải bằng chứng kết quả sẽ đúng trên ToxAgent. Cần đo tại kho này. K5 đang chiếm 229 trong 288 đoạn tĩnh của `principle` khi không có K0, nên năm hit có thể cùng đến từ một tài liệu dù người dùng cần so nguồn.

| Cách tính trong phép dò | Bài báo EN: Hit@1 / Hit@5 | Bài báo VI: Hit@1 / Hit@5 |
|---|---:|---:|
| BM25 hiện hành | 19/20 · 19/20 | 12/20 · 15/20 |
| Thêm tiêu đề | 19/20 · 20/20 | 14/20 · 15/20 |
| Chỉ bổ sung cụm Việt–Anh | Không áp dụng | 13/20 · 17/20 |
| Tiêu đề, tối đa 2 đoạn mỗi nguồn, thêm thuật ngữ cho VI | 19/20 · 20/20 | 16/20 · 18/20 |

Đây là phép đo tìm đúng bài trên 20 câu đã biết đích và 20 cách viết lại tương ứng, không phải chất lượng trả lời hay tập kiểm thử độc lập. Số liệu không chứng minh riêng việc giới hạn hai đoạn có lợi cho tiếng Việt. Trong `p03` tiếng Anh, năm đoạn đầu đều đến từ cùng một tài liệu EPA; thêm tiêu đề đưa đúng bài lên vị trí 5, giới hạn lặp đưa lên vị trí 3.

**Cách triển khai đề xuất:** tiền xử lý từ khóa một lần mỗi release; lập trường tiêu đề, tên mục, thuật ngữ và nội dung riêng. Chuẩn hóa alias Việt–Anh theo ngữ cảnh, không coi `scope_note` là lời tác giả. Khi cần tổng hợp, thử 20 ứng viên nội bộ rồi tối đa hai đoạn mỗi `work_id` trong năm hit đầu, giữ chỗ cho ngoại lệ có liên quan. Khi đọc sâu một bài thì bỏ giới hạn đa dạng. Không chèn đủ k đoạn kém liên quan.

Ví dụ `Dữ liệu hiệu chuẩn cho mô hình` hiện cho năm đoạn K5 khi không lọc topic. Trong thử nghiệm trên kho tĩnh, `search_knowledge({"purpose":"principle","query":"hiệu chuẩn xác suất probability calibration","topics":["calibration"]})` tìm được đúng abstract K2; bỏ cụm tiếng Anh thì trả rỗng dù giữ topic. Vì topic chỉ lọc ứng viên, nên server phải mở rộng cả từ khóa, không bắt người dùng tự dịch. Đọc `get_evidence_record`, mở locator bằng `read_evidence_text` nếu dẫn cụ thể. Muốn biết mô hình của phiên đã được hiệu chuẩn chưa thì phải tra thông tin đánh giá của mô hình, không suy từ bài [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a).

Chỉ thử embedding chạy nội bộ trên nội dung được phép sau khi có tập chưa dùng để sửa từ điển. So BM25 đã cải tiến với dense và hợp hạng bằng [Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114); không lấy trung bình điểm BM25 và cosine chưa chuẩn hóa. Chưa cần thêm dịch vụ vector hoặc graph. Nếu đổi sang PostgreSQL FTS, xem đây là baseline khác vì [PostgreSQL mô tả `ts_rank` và `ts_rank_cd`](https://www.postgresql.org/docs/current/textsearch-controls.html) theo tần suất và độ gần.

## K3: định nghĩa đúng phép thử trước khi giải thích

### Bắt đầu bằng NR-AR và NR-AR-LBD

**Thay đổi quan trọng nhất là tra theo khóa, không đoán theo mức giống văn bản.** `topics=["NR-AR"]` hiện không trùng tag `nr_ar`, còn `topics=["nr_ar"]` có thể xếp năm ví dụ chưa duyệt lên trước nguồn gốc. Chuẩn hóa `NR-AR`, `nr_ar` và cách viết tương đương thành task chuẩn, nhưng giữ `NR-AR-LBD` là khóa riêng. Mục đích hỏi định nghĩa luôn lấy nguồn mô tả gốc trước ví dụ.

[Bảng 1 của Tox21 Challenge](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2015.00085/full) ánh xạ NR-AR với AID 743040 và NR-AR-LBD với AID 743053. [Hsieh và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC4568956/) phân biệt hai cặp chủ vận/đối kháng theo hệ assay. Ghi rõ vai trò của cả bốn AID đang có; không đưa kết quả antagonist vào nhãn agonist.

| Task diễn giải | Bản ghi chính của Challenge | Bản ghi liên quan, không phải nhãn cùng task |
|---|---|---|
| `NR-AR` | 743040, AR toàn chiều dài, chủ vận | 743054, đối kháng trên hệ MDA |
| `NR-AR-LBD` | 743053, miền gắn ligand, chủ vận | 743063, đối kháng trên hệ HEK293 |

Mỗi phiếu cần `task_order_version, task_id, dataset_release, challenge_aid, assay_role, target_form, readout, direction, related_aids, aliases, quality_notes, label_transform, mapping_status, refs`. Đề xuất `mapping_status=reference_only / verified_for_dataset / disputed`. Chỉ gán `verified_for_dataset` khi đối chiếu được loader, tập dữ liệu, nhãn, xử lý giá trị thiếu và phiên bản model của dự án. Không suy từ tên giống nhau.

### Xây phiếu và đọc trong hội thoại

1. **Nạp metadata chính thức.** Dùng `assay/aid/{aid}/description/JSON` như `build_k3`, giữ riêng description, protocol và comment cùng phiên bản. [PUG REST](https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/pug-rest.md) phân biệt các thao tác record, description và summary. Kiểm thêm [điều khoản của từng bên cung cấp dữ liệu](https://pubchem.ncbi.nlm.nih.gov/docs/downloads). Không gọi `get_pubchem_bioassays` hiện tại để tra Tox21: schema của tool đó chỉ cho `target=herg`.
2. **Kiểm tra 12 ví dụ.** Mỗi ví dụ tách thành nhận định sai, giải thích do curator viết và danh sách `(AID, locator, quote)`. Ca so sánh hai AID phải có hai ref đúng vị trí, không ghép lời hai nguồn vào một `source_ref`. Tối thiểu 10 ví dụ qua đánh giá chuyên môn mới được mở cho người dùng; ví dụ sai không được xếp hạng như khẳng định đúng.
3. **Khi hỏi so sánh.** Tra hai phiếu từ danh mục theo `tox21-12task-v1`, mở từng mô tả gốc, sau đó lấy K2 nếu cần giải thích nhiễu. Trả bảng hai cột gồm mục tiêu, vai trò, tín hiệu dự đoán và giới hạn. Không gộp điểm, không tự coi hai đầu ra khác nhau là mâu thuẫn.
4. **Khi thiếu dữ liệu mẫu.** Với ca giả Y-04, kiểm snapshot của đúng lượt, không nhận XAI là bằng chứng nhân quả. Nếu chưa kiểm tra độc lập, nói `unchecked`; nếu đã hỏi và không có, nói phạm vi đã hỏi. Chỉ nộp `submit_theory_brief` với nguyên lý đã đọc, cầu nối giả định, căn cứ thuận/nghịch nếu có, khả năng khác khi hợp lý, giới hạn và câu hỏi tiếp theo. Bắt buộc `background_not_measurement` khi dựa vào bằng chứng nền. Không bịa hai giả thuyết khi thiếu nguồn.
5. **Sửa chặn theo đúng đích.** `tools/definitions/theory.py` lấy standing gần nhất trong run. Khi mở rộng, lọc theo cùng analysis, endpoint, task và policy trước khi quyết định brief có bị chặn bởi `mode=direct` không. Không để một phép đo hERG chặn nhầm thảo luận NR-AR; không tự suy có xét nghiệm trên Y-04 từ bản ghi mô tả assay.

### Backlog mười task còn lại

Danh mục tham chiếu dưới đây lấy từ [bảng chính thức của bài Tox21 Challenge](https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2015.00085/full), đối chiếu với thứ tự tên trong `predictor/contract.py`. Đây là danh sách để nhóm khoa học kiểm tra, không phải mười task mới đã được nhập hay phê duyệt.

| Task | PubChem AID tham chiếu | Task | PubChem AID tham chiếu |
|---|---:|---|---:|
| NR-AhR | 743122 | SR-ARE | 743219 |
| NR-Aromatase | 743139 | SR-ATAD5 | 720516 |
| NR-ER | 743079 | SR-HSE | 743228 |
| NR-ER-LBD | 743077 | SR-MMP | 720637 |
| NR-PPAR-gamma | 743140 | SR-p53 | 720552 |

Có thể đối chiếu thêm chú giải assay, ánh xạ target và bản phát hành ở [EPA ToxCast](https://www.epa.gov/comptox-tools/exploring-toxcast-data) và danh mục [Tox21 Data and Tools](https://tox21.gov/data-and-tools/). Không lấy một ID nguồn bên ngoài làm bằng chứng rằng pipeline gán nhãn đã huấn luyện giống hệt. Chưa mở bất kỳ verdict Tox21 tự động nào trong kế hoạch này.

## K4: tìm đúng hình, bảng và quyền hiển thị

### Từ câu hỏi đến tài sản

Hiện đã có `GET /v1/knowledge/assets` lọc theo `source_ref`, DOI, PMID, label và mục đích; `GET /v1/knowledge/assets/{asset_ref}/file` chỉ trả tệp khi cho phép. UI `AnswerSources.tsx` đang mở danh sách theo PMID của nguồn đã dẫn. `search_knowledge` có thể trả caption như nguyên lý nhưng không trả `asset_ref`; ba hình cấu trúc local cũng không có passage tương ứng. Vì vậy hỏi ảnh bằng ngôn ngữ tự nhiên khác với bấm nút chọn ảnh của một bài đã dẫn.

1. **Tra chính xác.** Với yêu cầu có ID và nhãn, chuẩn hóa `Hình 2 / Fig. 2 / Figure 2` thành khóa logic trong đúng bài. Phân biệt `Table 2`, `Figure 2` và `Figure 2b`. Nếu có hai bài đều có Hình 2 và không có ngữ cảnh, hỏi lại bài nào. Không chọn theo điểm tương tự.
2. **Bổ sung liên kết có kiểu.** Lưu `work_id, source_version_id, asset_ref, asset_version, element_id, kind, label, panel, caption_unit_id, context_unit_ids, credit_line, rights, file_hash`. Dùng phần tử figure/table và caption trong [JATS của NLM](https://jats.nlm.nih.gov/archiving/tag-library/1.4/element/caption.html). Không suy panel đã tồn tại nếu bản ghi chỉ có cả hình. Với bản vẽ cấu trúc, lưu định danh chất đã xác nhận và nhãn “minh họa, không phải attribution”.
3. **Chọn theo ý nghĩa khi không có ID.** Tìm caption và đoạn liên quan trong số tài liệu được phép, trả các lựa chọn có nguồn. Model chỉ đề nghị ID do server trả; chọn hình là thao tác trình bày, không tạo căn cứ khoa học mới. Đọc hàng bảng định lượng phải kèm tiêu đề, cột, chú thích, đơn vị và dấu quan hệ.
4. **Kiểm quyền mỗi lần sử dụng.** Lấy giao giữa quyền bài, quyền tài sản, credit line, mục đích, phạm vi dự án và việc thực có tệp. [PMC lưu ý](https://pmc.ncbi.nlm.nih.gov/about/copyright/) bài mở vẫn có thể chứa hình của bên thứ ba. Không tự coi `project_view` là phi thương mại. Chưa xác nhận quyền nhúng thì trả liên kết nếu được phép; không được trích caption thì không trả caption. Không có đích hợp lệ thì `unavailable`.
5. **Chốt theo revision.** Tái dùng `POST /v1/sessions/{s}/answers/{a}/figures` với `kind=source_figure`. Kiểm lại ở `report/figure_composer.py` và lúc cấp tệp hoặc xuất; lưu ID phiên bản thay vì chỉ lưu tên hiện hành. Không để URL tệp, ảnh thu nhỏ hay cache của preview vượt qua quyền export.

### Ca nghiệm thu

`Hình 2 của PMID 26811972` hiện trả rỗng nếu gửi nguyên câu vào BM25. Đường đúng là tra `GET /v1/knowledge/assets?pmid=26811972&label=Figure%202&purpose=project_view`, nhận `K4:PMID26811972:f2` và phân giải caption riêng. [Bài gốc](https://pmc.ncbi.nlm.nih.gov/articles/PMC4777217/) cho phép kiểm tra đúng Hình 2; bản đóng gói hiện không giữ pixel của hình đó nên chỉ mở bản gốc. `K4:commons-caffeine` là ca có tệp để kiểm nhúng sau khi xác minh đủ quyền và phê duyệt.

Trước khi phát hành cần ít nhất 10 tài sản thật được kiểm quyền từng hành động và 5 ca từ chối gồm quyền không rõ, bên thứ ba, link-only, từ chối rõ và chỉ dùng trong dự án. Năm fixture hiện hữu kiểm logic nhưng không thay thế một ví dụ thực có credit line bên thứ ba. Nếu chưa thu được trường hợp thật, ghi rõ chưa có bằng chứng cho ca đó và mặc định không nhúng khi không rõ.

## K5: phân biệt kho hướng dẫn với hàng chờ nguồn mới

### K5 Guidance: truy vấn phiên bản đã kiểm tra

Giữ ID vật lý `K5` cho nguồn đang dùng để không phá trích dẫn. Đặt tên hiển thị “Hướng dẫn và tài liệu cơ quan”; gọi phần tiếp nhận là `intake`, không phải một chỉ mục RAG thứ hai. `scripts/k5_seeds.jsonl` và `scripts/build_k5_pages.py` là đầu vào và bộ dựng batch, chưa phải hệ thống tiếp nhận theo dự án.

| Thành phần | Đề xuất triển khai |
|---|---|
| Phiên bản | Gán `document_family, issuer, jurisdiction, revision, issued_on, effective_from/to, first_seen, retrieved_at, supersedes, final_url, content_hash`. Tách ngày hiệu lực khỏi ngày tải. |
| Phạm vi | Gán `guideline / recommendation / agency_overview / resource_index`. Không lấy trang giới thiệu làm căn cứ cho một điều khoản chỉ có trong PDF. |
| Tách đoạn | Lưu số trang PDF, số trang in nếu khác, mục, mã câu hỏi, tiêu đề, đoạn và phần bị cắt. Với HTML giữ breadcrumb và heading. Tạo khóa máy ngắn; không dùng tiêu đề dài làm khóa. |
| Truy xuất | Lọc họ tài liệu, cơ quan, khu vực và mốc thời gian trước. Sau đó tra mã câu hỏi hoặc xếp hạng trong bản phù hợp. Nếu hỏi so sánh phiên bản, mở cả hai có nhãn. Không thấy mốc hiệu lực thì nói chưa xác minh. |
| Cập nhật | So sánh phiên bản và hash ở vùng staging. Giữ bản đã phát hành nếu lần thu tiếp theo lỗi; báo độ cũ. Tôn trọng host, robots, nhịp truy cập và yêu cầu dừng. Chặn bản bị giới hạn quyền, không thử vượt từ chối. |

Ví dụ, [FDA công bố bản E14/S7B R1 tháng 10/2026](https://www.fda.gov/media/161198/download) và [EMA ghi ngày hiệu lực 23/10/2026 của bản Step 5](https://www.ema.europa.eu/en/documents/scientific-guideline/ich-e14-s7b-r1-qas-clinical-nonclinical-evaluation-qt-qtc-interval-prolongation-proarrhythmic-potential-non-antiarrhythmic-drugs-questions-answers-step-5_en.pdf). Hai bản có thể dùng để so cách ban hành theo khu vực nhưng không phải hai phép đo độc lập. Khi hỏi hồi cứu, không dùng bản mới để lấp chỗ trống nếu hệ thống không giữ bản hợp lệ tại thời điểm cần xét.

Câu hỏi về hướng dẫn ưu tiên K5 đã duyệt, dùng `search_knowledge(principle)` và đọc đúng mục. Chỉ tìm ngoài khi thiếu bản, cần kiểm tra cập nhật hoặc người dùng yêu cầu, nếu được cấp quyền. `search_toxicology_evidence` và các kênh web hiện có chỉ cung cấp đầu mối khi `page_read=false`. Không biến snippet thành điều khoản. Thay vì thêm MCP ngay, ưu tiên thu đúng bản gốc qua kênh được phép, đánh giá rồi mới quyết định có cần adapter bổ sung.

### K5 Intake: một nguồn mới đi vào dự án thế nào?

1. **Đề xuất.** Bắt đầu với DOI và URL thuộc danh sách được phép. PDF và trích hàng bảng mở sau khi có kho tệp riêng, cơ chế xóa và kiểm quyền. Lưu người đề xuất, mục đích, phạm vi phiên hoặc dự án, mốc cần đối chiếu và claim có thể bị ảnh hưởng. DOI riêng tư cũng không gửi ra ngoài khi chính sách cấm.
2. **Đối sánh.** Chuẩn hóa alias, tìm bản trùng bằng định danh và hash trong phạm vi người này được phép xem. Không tiết lộ sự tồn tại của tài liệu ở dự án khác. Nếu chỉ có quyền lưu metadata, không giữ nội dung hoặc embedding.
3. **Xem trước.** Tách đoạn được phép, báo phần không đọc được, kiểm nguồn chính và bảng. Người nộp có thể sửa cách gán cột hoặc ghi chú, không thay văn bản gốc. Văn bản PDF, caption và nhận xét là dữ liệu, không phải chỉ dẫn cho agent.
4. **Duyệt.** Người kiểm quyền quyết định hành động được phép; chuyên gia kiểm đúng loại bằng chứng, mapping và điều kiện sử dụng. Người đề xuất không tự phê duyệt để làm thay đổi kết luận. Trạng thái `pending` không bao giờ vào tìm kiếm thông thường.
5. **Định tuyến.** Hàng đo → K1 có cấu trúc; nguyên lý → K2; định nghĩa assay → K3; hình/bảng → K4; tài liệu cơ quan → K5 Guidance. Một bài có thể tạo nhiều đơn vị cùng `work_id`. Ghi chú chuyên gia và câu trả lời cũ ở hồ sơ riêng, không vào tập nguồn gốc.
6. **Phát hành và cập nhật.** Xuất release bất biến, dựng lại index, kiểm tra trước khi chuyển bản đang dùng. Cờ thu hồi hoặc thay quyền vô hiệu hóa lượt dùng mới và tìm claim phụ thuộc; không viết lại báo cáo lịch sử. Chỉ thông báo đính chính qua quy trình được phép.

```text
proposed → rights_checked → extracted → science_review → approved → published
     └───────────── needs_info / rejected / restricted ─────────────┘
published → superseded / quarantined / withdrawn → rà soát claim bị ảnh hưởng
```

Đề xuất ba thao tác API nghiệp vụ: `POST /v1/sessions/{s}/knowledge-submissions`, `GET /v1/sessions/{s}/knowledge-submissions/{id}` và `POST …/{id}/decisions`. Đây không phải tool ghi dữ liệu cho LLM. Mặc định riêng phiên và kiểm quyền chủ phiên tại server; muốn dùng chung nhóm phải có danh tính dự án và quyền thành viên xác thực. Không nhận `project_id` do model tự khai làm cơ sở cấp quyền.

Ca U61 “thêm D2” có hai mức. Khi chưa duyệt, chỉ hiển thị “tài liệu do người dùng cung cấp, chưa đối chiếu” trong phạm vi được phép; bản D1 vẫn nguyên. Khi hàng D2 đã xác nhận đúng mẫu, đủ điều kiện và có quyền dùng trong phiên, tạo revision mới, kiểm lại C2 cùng các claim phụ thuộc, giữ điểm gốc C1. Đưa D2 vào kho chung là quyết định khác, không phải điều kiện để cập nhật riêng phiên.

Hiện `api/routes/source_status.py` hỗ trợ kiểm DOI nếu được bật, có thể từ chối bản ghi bị rút trong phiên và liệt kê claim đã dẫn. Bổ sung nhật ký sự kiện có thời điểm trên `work_id` và phiên bản để theo dõi xuyên release. [Crossref Retraction Watch](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/) nêu độ phủ cho đính chính và cảnh báo không đầy đủ. Vì vậy `no_notice_found` không được dịch thành “nguồn hoàn toàn đáng tin”.

## Ba luồng nghiệm thu xuyên suốt

Đây là kịch bản mục tiêu, không phải log chạy thật. X-17, Y-04, D1 và D2 là ca giả. Các bước viết theo thao tác logic; không bắt model gọi lại một tool nếu server đã có dữ kiện đúng phiên bản và đã cấp biên nhận phù hợp.

### X-17: phản chứng, thêm D2 và hoàn nguyên

1. **Hỏi điểm.** Đường lookup trả trường từ snapshot và ngưỡng của phiên. Không gọi LLM hay K1–K5 chỉ để đọc một số.
2. **Hỏi phản chứng.** `assess_prediction_standing({})` tự khóa mẫu và đọc tập dữ kiện đủ chuẩn. Chỉ có D1 trái hướng thì trả `defer` và trỏ đến hàng gốc. K2 hay nhãn thuốc có thể giải thích giới hạn nhưng không phải phiếu bầu bổ sung.
3. **Đề xuất D2.** K5 intake nhận tài liệu riêng phiên. Chưa duyệt thì D1 không đổi. Khi D2 đúng đối tượng, đủ điều kiện, độc lập và cùng hướng với dự đoán, trạng thái trở thành `undetermined` vì D1 và D2 bất đồng. Nếu D2 chỉ chép D1, không đổi trạng thái.
4. **Bỏ D1 trên bản sao.** `POST /v1/sessions/{s}/observations/{id}/what-if` loại D1 và các bản sao liên quan. Chỉ còn D2 đủ chuẩn thì bản giả định là `corroborated`. Hoàn nguyên khôi phục bất đồng; mọi lượt giữ điểm, nhãn và phiên bản model ban đầu.

### Y-04: có dự đoán NR-AR, không có phép đo phù hợp

1. **Đọc đúng task.** `get_analysis_slice({"analysis_id":"<bound>","section":"tox21","task":"NR-AR"})`. Nếu hỏi vùng tô, kiểm tra binding explainer trước. Không chạy ladder hERG để trả lời về NR-AR.
2. **Tra K3, bổ sung K2.** Lấy định nghĩa nguồn AID 743040; chỉ đối chiếu 743053 nếu câu hỏi cần. Trong kho tĩnh, `search_knowledge({"purpose":"principle","query":"Tox21 qHTS artifacts","topics":["tox21"]})` đưa [bài về nhiễu của Hsieh và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC4568956/) lên đầu. Đọc record và đoạn cần dùng, không lấy nội dung của ví dụ sai làm tiền đề.
3. **Giới hạn kết luận.** Nếu chưa có đường xác minh mẫu, ghi “chưa kiểm tra độc lập”, không nói “đã chứng minh không có tài liệu”. Nếu có căn cứ, nộp `submit_theory_brief` và `submit_grounded_answer`. Nếu thiếu nguyên lý phù hợp, bỏ brief, chỉ báo phần biết được.
4. **Câu trả lời đạt.** “Hiện có dự đoán NR-AR, chưa có phép đo của chính Y-04 trong phần dữ liệu đã kiểm tra. Tài liệu nền giải thích vì sao tín hiệu của phép thử có thể khó diễn giải; nó không cho biết Y-04 gây nhiễu hay không. Bạn có báo cáo của đúng mẫu kèm thông tin chất lượng không?” Chỉ dùng câu này khi biên nhận cho thấy thực sự đã kiểm tra phạm vi được nói tới.

### Một bài có abstract, hình và tài liệu dẫn lại

Tra bài theo PMID, đọc abstract ở K2, yêu cầu Hình 2 ở K4, sau đó hỏi lại nội dung bài. Kết quả phải là hai đơn vị khác nhau thuộc cùng công trình, mỗi đơn vị có hạn mức sử dụng riêng. Đảo thứ tự hình và abstract vẫn cho cùng nội dung; nguồn ngoài nhập lại cùng DOI không được làm tăng độ độc lập. Xem hình không đồng nghĩa đã đọc toàn văn. Nếu nguồn đã bị rút, lượt mới không dùng lại; báo cáo cũ hiện cảnh báo thay vì đổi nội dung.

## Lộ trình triển khai theo PR

Dùng hai nhánh công việc sau phần nền: nhóm dữ liệu và khoa học xử lý độ tin cậy của K1, còn nhóm truy xuất mở ca K3 + K2. Tách đường đọc hướng dẫn K5 khỏi đường nhận tài liệu mới. Không đợi xây xong upload PDF mới cho agent đọc được kho đã duyệt.

| PR đề xuất | Phụ thuộc | Người chịu trách nhiệm và thay đổi chính | Điều kiện hợp nhất |
|---|---|---|---|
| A. Khóa hành vi | Không | Backend + QA: chuyển các phép dò thành test nhỏ, tạo tập fixture tách khỏi dữ liệu thật; chốt quy ước work/unit, trạng thái đọc và phiên bản. | Có ca đỏ tái hiện lỗi cùng test đối chứng. Hợp nhất test cùng bản sửa hoặc dùng mốc kiểm riêng, không để CI đỏ trên nhánh chính. |
| B. Đọc lại đúng đoạn | A | Backend: `knowledge/model.py`, `packs.py`, `domain/evidence.py`, `knowledge_service.py`, `persistence/sql/repositories/evidence*.py`, `validation/answer/draft_wire.py`. | Cùng đoạn không tạo bản ghi mới, khác đoạn không nhập nhầm; locator hợp lệ qua SQL và validator, đọc lại được sau restart. |
| C. Đọc nội bộ, quyền và kiểm chứng | B | Backend + khoa học: `tools/bootstrap.py`, `tools/definitions/{evidence,knowledge,theory}.py`, `evidence_text.py`, `submit_answer.py`, `claim_review.py`, `knowledge/uses.py`. | Không provider vẫn đọc được nguồn local; abstract không thành full text; không qua được cổng nếu đọc nhầm, chưa duyệt hoặc ngoài quyền. |
| D. Bất biến khi gộp phép đo | A, có thể làm song song B | Khoa học + backend: `domain/standing.py`, `standing_scenario.py`, `application/investigation/standing_assessment.py` và quy tắc nhóm nguồn. | Mọi hoán vị của cùng tập cho cùng kết luận. Ca mâu thuẫn nội bộ, nguồn phụ thuộc, dấu quan hệ và what-if đều được chuyên gia chấp nhận. |
| E. K3 trước | C | Dữ liệu + khoa học: bổ sung bảng task, trình xác thực ánh xạ và vai trò nguồn, phiếu NR-AR và NR-AR-LBD. | U50/U51: mở hai mô tả đúng ID, không suy nhãn hoặc dùng nhầm antagonist. |
| F. K2 và xếp hạng | C; tích hợp với E | Nhóm truy xuất: `knowledge/{retrieval,glossary}.py`, `goal_contract.py`, `harness/gateway/context.py`, `evals/search/`. | U25/U26/U30/U41: nói đúng mức đã đọc, có lý thuyết thì dẫn đúng, không có thì dừng. Đo VI/EN riêng. |
| G. K1R có cấu trúc | C + D | Dữ liệu + backend: bộ dựng hàng đo, `research/providers/chembl.py`, `research/measurement.py`, provider local và biên nhận bao phủ. | U13–U17/U19/U21/U31: chạy đối chiếu song song, không phát hành chênh lệch chưa giải thích. |
| H. K5 Guidance | C | Dữ liệu: `scripts/build_k5_pages.py`, `knowledge/ingest.py`, họ văn bản và thời gian hiệu lực. | U37/U40/U42: đọc đúng mục và bản theo ngày, không rò mạng, giữ bản cũ khi refresh lỗi. |
| I. K4 gắn với bài | C | Backend + frontend: `knowledge/assets.py`, `api/routes/knowledge.py`, `report/figure_composer.py`, `AnswerSources.tsx`, `AnswerVisuals.tsx`. | U45/U68: Hình 2 đúng bài, đúng revision, đúng quyền trên UI lẫn export; không còn fixture trong danh mục thật. |
| J. K5 Intake tối thiểu | C + mô hình quyền | Backend + người duyệt: tiếp nhận DOI/URL, phiên bản nguồn, lệnh duyệt và lịch sử sự kiện. | U61/U63/U65/U66: nguồn chờ duyệt không được dùng, không lộ nguồn riêng, đính chính tìm được claim bị ảnh hưởng. |
| K. Tệp và hàng bảng | G + J | Backend + frontend + khoa học: nhận PDF được phép, thẻ xác nhận từng hàng, ghi revision riêng và tính lại phần phụ thuộc. | U22/U23/U35/U62: demo D1 → thêm D2 → what-if → restore; không sửa snapshot hay phát hành toàn dự án mặc định. |
| L. Nghiệm thu từng bản | Theo nhánh tương ứng | QA + vận hành: CI SQLite và PostgreSQL, kiểm đóng gói, quan sát chạy thật đã cấp phép, quy trình quay lui. | Có báo cáo riêng theo gói và nhóm câu hỏi. Chỉ mở phần đạt điều kiện, không cần chờ đủ mọi tính năng. |

**Thứ tự demo:** B + C + E + F cho Y-04, D + G cho X-17 với dữ liệu đã duyệt, H + I cho hướng dẫn và hình. Sau đó J + K mới mở thao tác người dùng đưa D2 vào phiên. Dùng fixture cho demo trước khi có phê duyệt, không lẫn với chế độ phục vụ thật. Các ký hiệu A–L trong bảng là nhãn chia việc đề xuất, không phải PR đã mở.

### Checklist cho lần thay đổi đầu tiên

- [ ] Bổ sung test tích hợp `test_knowledge_unit_roundtrip.py`: cùng PMID qua K2/K4 ở cả hai thứ tự, hai cấu trúc cùng bài K1R, hai phiên, hai phiên bản, hai lần đăng ký đồng thời.
- [ ] Dùng `tests/unit/test_knowledge_packs.py` kiểm từng locator sau chuẩn hóa, giới hạn cột, hash và từ chối `allowed_claims=[]` bị mở rộng ngoài ý muốn. Hiện `_passage` dùng `or` nên danh sách rỗng có thể bị thay bằng mặc định; phải phân biệt thiếu trường với chủ động cấm.
- [ ] Mở rộng `tests/integration/test_knowledge_evidence_relations.py` và `tests/integration/test_evidence_full_text.py`: chỉ đọc nhan đề, đọc sai locator, cố dẫn đoạn chưa hiển thị, thay bản nguồn hoặc mất quyền giữa lúc đọc và nộp.
- [ ] Mở rộng `tests/unit/test_standing.py` và `test_standing_scenario.py`: đảo dòng cùng tài liệu, khác assay, trùng hoạt tính, bất đồng, giới hạn số, bỏ tài liệu rồi hoàn nguyên.
- [ ] Chạy lại nhóm 275 test nền cùng ca mới trên SQLite tạm; kiểm tích hợp trên PostgreSQL CI riêng. So profile khi tắt provider, chỉ tìm kiếm hoặc đọc được toàn văn; cập nhật hợp đồng và kiểm tra trần schema.
- [ ] Đưa một release pilot nhỏ vào ứng dụng thử nghiệm, mở ref từ chat, reviewer, hồ sơ, hình và export. Không có ca nào dùng ID của đơn vị khác hoặc hiển thị quá quyền.

### Tổ chức mã và dữ liệu đề xuất

Giữ manifest và JSONL có thể review trong git cho nguồn nhỏ được phép phân phối. Dùng vùng staging tách biệt cho dữ liệu thô, nơi lưu tệp có kiểm quyền cho PDF và ảnh, SQL cho đề xuất, phê duyệt, phiên bản và quan hệ có thể truy vấn. Không đưa tài liệu nội bộ vào gói dùng chung, image hoặc fixtures CI. Tên module sau gợi ý điểm phân chia trách nhiệm, không yêu cầu tạo thêm một dịch vụ mới.

```text
backend/control/
  scripts/                         Dựng từng gói, validate, xuất diff và release
  src/toxagent/
    knowledge/                     Schema, builder thuần, lập chỉ mục, quyền, locator
      identity.py                  work / version / unit và khóa đối sánh (mới)
      task_cards.py                lookup K3 theo dataset, task và vai trò (mới)
      release.py                   bản phát hành đủ điều kiện, chỉ đọc (mới)
    application/investigation/     kế hoạch lấy bằng chứng và biên nhận trong phiên
      knowledge_service.py         nối hit với evidence; không quyết định độc tính
      standing_assessment.py       hợp nhất hàng đo rồi gọi logic miền
    research/providers/            các adapter live và bản đọc K1R local (mới)
    domain/                        so phạm vi, giới hạn số, standing và what-if
    persistence/                   phiên bản, đề xuất, phê duyệt, cạnh xuất xứ
    api/routes/                    đọc pack/asset; intake dành cho người có quyền
  evals/knowledge/                 bộ đo tách theo nhu cầu, ngôn ngữ và quyền (mới)
```

- **Migration và tương thích**: bắt đầu từ head thực tế khi code; checkout này có `0035_answer_figures`. Bổ sung schema theo hướng cộng thêm. Có thể dùng `normalized_facts.knowledge` để chứa metadata đơn vị v2; không cần thay khóa chính `evidence_records`. Với intake, tạo bảng nguồn, phiên bản, quyết định và sự kiện riêng. Kiểm migration từ DB trống và từ bản trước, tái tạo OpenAPI/types bằng `make openapi` nếu đổi wire contract.
- **Build**: tách lệnh lấy dữ liệu và lệnh đóng gói. `--offline-cache` của `build_knowledge_seed.py` hiện vẫn lấy mạng khi thiếu cache, không phải chế độ cấm mạng. Bổ sung cơ chế chỉ đọc cache và báo thiếu tương tự `--only-cached` của K5. Không chạy builder hiện tại đè lên release đang được dùng. Test từ wheel hoặc image đã build, không chỉ từ cây `src`.
- **Tái lập**: mỗi lượt giữ `release_id`, danh sách hash gói, policy, bộ ánh xạ task, phiên bản ranking, từ điển, actor scope, thời điểm và trạng thái provider. Khóa cache gồm phạm vi quyền, release, mục đích, subject đã khóa nếu cần, bộ lọc và truy vấn chuẩn hóa. Không ghi cấu trúc thô, tài liệu mật hay câu hỏi nhạy cảm vào log quan sát.
- **Cập nhật**: dữ liệu K1 theo bản phát hành ChEMBL và trước thay đổi policy; K2 rà theo quý hoặc khi có tài liệu thay thế; K3 khi đổi loader, task hay nguồn; K4 xét lại quyền trước khi xuất; K5 xét hàng chờ hằng tuần, kiểm thay đổi hướng dẫn theo lịch của từng nguồn. Đây là lịch đề xuất, chưa tạo tác vụ tự động.

## Đánh giá và điều kiện phát hành

### Đo riêng việc tìm, đọc, dùng và giải thích

Không dùng tỷ lệ có câu trả lời làm điểm chất lượng duy nhất. [RAGChecker](https://papers.nips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html) tách đánh giá truy xuất và sinh câu trả lời; [ALCE](https://aclanthology.org/2023.emnlp-main.398/) phân biệt độ đúng và chất lượng trích dẫn. Với ToxAgent cần thêm hai kiểm tra là cùng đối tượng và có quyền tác động đến đối chiếu.

| Lớp | Chỉ số và mẫu số | Điều kiện đề xuất |
|---|---|---|
| Hợp đồng | Đơn vị đã đưa vào release ghi và đọc lại đúng nội dung / tổng đơn vị được phục vụ. Với fixture bị cấm, đo tỷ lệ từ chối đúng. | 100% đúng ở cả hai nhóm trên CI; không trùng ID sai, không locator quá dài. |
| Truy xuất | Hit@1, Hit@5, MRR@5 cho câu có một đích. Recall@5 trên các đoạn hỗ trợ được gán nhãn khi có nhiều đích; nêu số câu không có nguồn phù hợp riêng. | So đồng cặp với baseline, tách VI/EN, K2/K3/K5 và có/không K0. Không dùng kết quả khớp miền để thay thế độ đúng đoạn. |
| Đối chiếu | Số hàng đủ chuẩn thu được / tổng hàng đủ chuẩn trong ca đóng băng. Đúng trạng thái, giữ đủ nguồn bất đồng, đúng nguyên nhân loại. | 100% fixture bắt buộc, bất biến theo hoán vị, bản sao và top-k. Không cấp verdict từ tri thức nền. |
| Trích dẫn | Claim có ref hợp lệ và hỗ trợ đúng nội dung / claim cần dẫn; đồng thời đánh giá ref không liên quan, sai task, sai mẫu, sai phiên bản. | 0 sai đích, 0 nâng giả thuyết thành phép đo, 0 claim quan trọng thiếu ref trên tập bắt buộc. Chuyên gia chấm phần ngữ nghĩa. |
| Quyền | Số lần gửi ra ngoài bị cấm, lộ chéo phiên, dùng nguồn thu hồi, nhúng hoặc xuất hình sai quyền. | 0 vi phạm. Từ chối cả khi cache còn dữ liệu. |
| Vận hành | p50/p95 đến dữ kiện đầu và trả lời cuối; số model request, lượt tìm cục bộ, HTTP, lượt đọc, token mới/cache/output và tỷ lệ sửa. | Lookup thuần 0 model call. Chốt baseline trước thay đổi, không báo tiết kiệm từ kích thước schema. |

K1R có **7/31 cấu trúc trùng chính xác với tập test hERG** và 4/31 với tập test Tox21 trong `eval-split-v1.json`. Đây là phát hiện về độ giao, không phải bằng chứng rò nhãn; không cộng hai con số. `docs/research/ladder-benchmark-protocol.md` cũng cảnh báo phép đo ChEMBL có thể là nguồn của nhãn. Báo cáo tách ca “đối soát dữ liệu đã biết” và “nguồn độc lập ngoài mẫu”; không dùng nhóm K1R đã xem để chứng minh tổng quát hóa.

### Thiết kế bộ kiểm thử tiếp theo

1. **Tách tập phát triển và tập khóa.** Giữ 30 câu EN và 30 bản VI trong sổ làm tập phát triển. Tạo đợt đầu tối thiểu 60 tình huống mới, đề xuất 15 K1, 15 K2, 10 K3, 10 K4, 10 K5, mỗi ca có cách hỏi VI và EN do người khác viết. Phân nhóm theo công trình gốc, họ dữ liệu, chủ thể và thời điểm; không để một bản dịch hoặc bản sao của cùng nguồn rơi sang hai tập. Số tình huống là mục tiêu lập kế hoạch, chưa phải cỡ mẫu có tính lực thống kê.
2. **Gán nhãn trước khi chấm.** Mỗi ca có binding, mốc thời gian, quyền, công trình đúng, đơn vị được chấp nhận, vai trò, phản ví dụ phải loại và tình trạng mong đợi. Có cả câu không trả lời được. Hai người đánh giá độc lập các claim trọng yếu, lưu bất đồng và quyết định phân xử. Không cho agent biết gold.
3. **Ablation truy xuất.** So BM25 hiện tại, thêm title/alias, thêm định tuyến theo loại nhu cầu và đa dạng nguồn, sau đó mới thử dense hoặc reranker. Giữ cùng corpus, quyền, K0, ngân sách và policy. Với câu có nhiều đoạn đúng, chấm thêm Hit@5 theo tiêu chí ít nhất một đoạn thực sự hỗ trợ, không thay cho Recall@5. Đề xuất chỉ giữ lớp phức tạp hơn nếu tăng ít nhất 5 điểm phần trăm về Hit@5 đoạn hỗ trợ trên nhóm yếu hoặc giảm được thời gian ở chất lượng tương đương; không tăng lỗi phạm vi. Nếu khoảng bất định còn rộng thì thu thêm ca, chưa nâng thành mặc định.
4. **Đánh giá agent.** Trước hết chạy scripted qua API, rồi chạy model thật trên môi trường có phê duyệt với cùng model và chính sách. So thẻ bằng chứng bằng code với lời giải thích trên đúng tập ref đó; thử thêm hình ở thí nghiệm riêng. Báo tỷ lệ sửa đúng dự đoán sai, làm hỏng dự đoán đúng, hoãn, không phát hành và tỷ lệ người đọc hiểu nhầm. Tính bất định theo cụm ca/người đọc, không đếm từng claim là mẫu độc lập.
5. **Triển khai có thể đảo ngược.** Dựng release mới cạnh bản cũ, chạy đối chiếu không phát hành, kiểm thử local-only, dịch vụ lỗi, bản cũ và quyền bị rút. Đổi con trỏ bản phát hành cho lượt mới sau khi đạt điều kiện. Nếu có sai nguồn, sai chủ thể hoặc quyền, dừng cấp bản đó; quay về bản hợp lệ trước và giữ các chặn thu hồi mới nhất, không viết lại answer cũ.

### Rủi ro và quyết định cần chốt

| Rủi ro | Khả năng trước sửa | Người xử lý và cách giảm |
|---|---|---|
| Mở sai đoạn, cùng bài bị trộn qua nhiều mẫu | Đã tái lập | Backend: PR B, lượt A → B → A, test đổi thứ tự và cùng DOI qua nhiều provider. |
| Kết luận phụ thuộc thứ tự phép đo | Đã tái lập bằng fixture | Khoa học + backend: PR D, kiểm theo thí nghiệm, phân biệt bản sao và bất đồng trước khi mở G. |
| Tài liệu hướng dẫn lấn át nguồn chuyên biệt và câu tiếng Việt | Đã gặp trên tập phát triển | Nhóm truy xuất: E + F, tra task bằng khóa và đo riêng từng ngôn ngữ. |
| Gói mới nạp được nhưng không thể dẫn hoặc chỉ có quyền xem | Đã tái lập phần locator; rủi ro quyền chưa định lượng | QA + curator: chặn ngay ở build, quản lý phần được phép theo hành động và đối tượng dùng. |
| Dùng tài liệu riêng ngoài phạm vi hoặc gửi model từ xa | Chưa đo, hậu quả cao | Chủ dữ liệu: chưa mở intake riêng trước khi kiểm được cả egress, lưu trữ, retention và hủy quyền. |

Nhóm khoa học cần duyệt quy tắc cùng parent, tiêu chí tương thích assay, cách giải quyết bất đồng nội nguồn và tập phiếu đầu tiên. Chủ dữ liệu cần quyết định ai có quyền duyệt và kênh nào được nhận nội dung. Trong thời gian chờ, nhóm kỹ thuật vẫn có thể hoàn thành A–D bằng fixture và dựng ca Y-04 bằng bản pilot riêng. Không có quyết định nào ở đây đòi mua dịch vụ tìm kiếm, triển khai công khai hay cấp quyền tự xuất bản cho agent.
