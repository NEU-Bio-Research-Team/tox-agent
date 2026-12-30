# ToxAgent | 72 tình huống và thiết kế agent sau dự đoán

[Mục lục](README.md) · [Tóm tắt điều hành](executive-summary.md) · [72 tình huống](#danh-mục-72-tình-huống) · [Tiêu chí nghiệm thu](#phạm-vi-thử-nghiệm-và-tiêu-chí-nghiệm-thu)

**Đề xuất sản phẩm cho nhóm ToxAgent, 30/12/2026.** Sau khi predictor và explainer đã chạy, người dùng có thể hỏi: “Tôi nên hiểu kết quả này thế nào?”, “Điểm nào có thể sai?” và “Nếu chưa có dữ liệu, ta còn suy luận được gì?”. Agent phải trả lời cả ba câu bằng cùng một hồ sơ bằng chứng. Khi người dùng đưa thêm tài liệu hoặc bác bỏ một nguồn, chỉ phần lập luận bị ảnh hưởng mới thay đổi.

Đây là thiết kế để nhóm hình dung và lựa chọn tính năng, không phải tuyên bố các tính năng đã được triển khai. Các mẫu X-17, Y-04, số điểm, mã nguồn D1/D2 và hội thoại minh họa đều giả định. Hình caffeine là ví dụ sử dụng tài sản công khai có nguồn thật, không phải kết quả chạy độc chất.

## Vấn đề cần giải quyết

Một điểm số không nói được khi nào người đọc nên tin nó. Bản đồ tô màu cũng không chứng minh được cơ chế. Nếu một phép đo độc lập khác hướng với dự đoán, người đọc cần xem lý do và nguồn; nếu chưa có phép đo, họ vẫn cần một cách thảo luận có ích mà không biến lý thuyết thành kết quả của hợp chất.

[Bản kiểm toán](../../internal/audit/agent-layer-2026-12-29/architecture-audit.md) đã tìm thấy lỗi trình bày ở nhiều kênh, kể cả khi quy trình kiểm tra ở backend đã chạy. Trên 60 ca hERG có chủ đích của Study 4, nhánh bật đối chiếu chốt 31 nhãn; 8 nhãn sai đều rơi vào nhóm công cụ chưa phân định được. Đó là tín hiệu chọn ca thử nghiệm, không phải tỷ lệ lỗi thị trường hay chứng minh nguyên nhân. Xem phần Study 4 của [báo cáo thử nghiệm](../../results/ladder-benchmark-2026-12-24.md) và nhóm `BY FINAL STANDING` trong [sổ kiểm chứng](../../internal/audit/agent-layer-2026-12-29/evidence-notebook.md#kết-quả-đối-chiếu-tại-thời-điểm-kiểm-toán). Chưa có dữ liệu đáng tin để kết luận tần suất từng nhu cầu ngoài thực tế.

### Năm mục tiêu

- **Giải thích:** Người đọc tìm được điểm, nhãn, ngưỡng, phiên bản và giới hạn của explainer mà không phải đọc nhật ký chạy.
- **Phản biện:** Mọi cảnh báo có căn cứ phải đến được người đọc, ngay cả khi phần văn xuôi của model không được duyệt.
- **Thảo luận:** Khi thiếu dữ liệu trực tiếp, nêu được điều có thể suy ra, giả định, khả năng khác và một câu hỏi giúp phân biệt chúng.
- **Trình bày:** Chọn đúng hình, bảng hoặc văn bản theo nhiệm vụ; mỗi phần có thể truy ngược đến nguồn và đúng phiên bản.
- **Tích lũy tri thức:** Tái dùng tài liệu đã duyệt đúng quyền, không biến câu trả lời cũ của agent thành bằng chứng mới.

### Những việc không nên giao cho agent

Không tự ghi đè dự đoán, nâng giả thuyết thành phép đo, hoặc ra quyết định an toàn và lâm sàng thay chuyên gia. Không ép mọi câu hỏi đi qua web, RAG và reviewer. Không giao cho model tự điền giá trị vào hình khoa học, tự phê duyệt nguồn hoặc mở rộng quyền gửi dữ liệu. Không cần thay framework hoặc huấn luyện lại SMILESGNN để thử phần trải nghiệm này.

### Ai cần những chức năng này?

| Vai trò | Việc muốn làm | Dấu hiệu thành công |
|---|---|---|
| Nhà nghiên cứu độc chất | Tôi muốn xem bằng chứng mạnh nhất chống lại nhãn dự đoán để biết nên giữ hay hoãn nhận định. | Mở được đúng bản ghi và thấy vì sao nguồn đó được dùng. |
| Kỹ sư ML/XAI | Tôi muốn phân biệt lỗi đầu vào, lỗi áp ngưỡng, lỗi dự đoán và lỗi giải thích để chuyển đúng nhóm xử lý. | Có một gói tái lập ghi rõ phiên bản và phần sai. |
| Thành viên nghiên cứu hợp chất mới | Tôi muốn vận dụng lý thuyết dù chưa có phép đo để xây lập luận có thể bị bác bỏ. | Nêu được giả định còn thiếu mà không nhận nhầm đó là phát hiện thực nghiệm. |
| Người quản lý tri thức | Tôi muốn biết tài liệu nào được phép lưu, trích, hiển thị hình và dùng lại trong dự án. | Có trạng thái quyền theo tài sản, phiên bản và ngày rà soát. |
| Trưởng nhóm hoặc người phản biện | Tôi muốn đọc bản tóm tắt rồi hỏi ngược về một nhận định mà không phải đọc cả phiên chat. | Thấy căn cứ, điều còn bất đồng và lịch sử thay đổi. |

## Sáu trải nghiệm nên cho nhóm xem trước

Các nút trong ngoặc vuông là hành động đề xuất, không phải đường dẫn đang hoạt động. Phần này dành cho buổi thảo luận sản phẩm. Danh mục U01 đến U72 ở phần sau dành cho chọn phạm vi phát triển và viết ca kiểm thử.

### Một dự đoán, nhiều lần thay đổi mức tin

**Người dùng:** “Mô hình nói X-17 dương tính với hERG. Có đáng tin không?”

**ToxAgent:** “Điểm mô hình là 0,72, cao hơn ngưỡng phân lớp 0,50 của lần chạy này. Tuy nhiên, D1 là phép đo của chính X-17, đáp ứng điều kiện đối chiếu và cho kết quả khác hướng. Tôi sẽ đánh dấu nhãn này cần xem lại, không tự đổi nhãn gốc.”

![Minh họa điểm dự đoán và căn cứ khác hướng, không đặt hai phép đo khác đơn vị lên cùng một trục](assets/x17-nguon.png)

Thao tác: [Mở D1 tại đúng dòng] · [Vì sao không dùng N1?] · [Tìm thêm bằng chứng trái với D1].

**Người dùng:** “Vậy D1 có chứng minh mô hình sai không?”

**ToxAgent:** “D1 đủ để cảnh báo cho đúng phép đối chiếu này. Muốn kết luận sai so với nhãn tham chiếu, cần xác nhận nhãn chuẩn, cách quy đổi, phiên bản và điều kiện đo. Tôi chưa có cơ sở gọi tất cả dự đoán về X-17 là sai.”

**Người dùng:** “Tôi vừa đưa thêm D2, nó cùng hướng với dự đoán. Cập nhật đi.”

**ToxAgent:** “Nếu D2 đúng mẫu, đủ điều kiện và là phép đo độc lập, D1 và D2 bất đồng. Trạng thái đổi từ ‘cần xem lại vì có bằng chứng trái chiều’ sang ‘chưa phân định giữa hai phép đo’. Điểm mô hình vẫn là 0,72. Tôi có thể đặt hai nguồn cạnh nhau để bạn kiểm tra khác biệt.”

| Tại cùng snapshot mô hình | Trạng thái bằng chứng | Câu nên đặt đầu câu trả lời |
|---|---|---|
| Chỉ có P1 và explainer | Chưa đối chiếu | “Đây là dự đoán của mô hình. Chưa kiểm tra bằng nguồn ngoài.” |
| Chỉ có D1 hợp lệ, trái hướng | `defer` | “Không nên dựa riêng vào nhãn này.” |
| Chỉ có D2 hợp lệ, cùng hướng | `corroborated` | “Phép đo phù hợp với nhãn trong phạm vi đã so sánh.” |
| D1 và D2 độc lập, đều phù hợp nhưng bất đồng | `undetermined`, bất đồng trực tiếp | “Hai phép đo cùng phạm vi cho kết quả khác nhau.” |
| Chỉ có N1 của chất gần giống | `undetermined`, gián tiếp | “Có đầu mối tham khảo, chưa xác minh được X-17.” |
| Nguồn bị lỗi | Chưa truy cập được | “Chưa kiểm tra được nguồn này. Chưa thể nói có hay không có dữ liệu.” |

**Tính năng đáng làm:** “Nếu bỏ nguồn này thì sao?” tạo một bản phân tích giả định có nhãn riêng. Bỏ D1 khỏi góc nhìn tạm không xóa D1 khỏi hồ sơ. Nếu D2 chỉ trích lại D1, phải gộp theo nguồn gốc thay vì coi là hai quan sát độc lập.

### Khi không có dữ liệu của chính hợp chất

**Người dùng:** “Y-04 chưa có bài nào, chỉ có tín hiệu dự đoán ở NR-AR. Có gì đáng bàn không?”

**ToxAgent:** “Trong những nguồn đã kiểm tra, tôi chưa tìm được bản ghi phù hợp của Y-04. Ta có thể bàn về ý nghĩa của phép thử, nhưng hiện chỉ có dự đoán, chưa có tín hiệu thực nghiệm của Y-04.”

![Sơ đồ giả thuyết về Y-04 khi chưa có dữ kiện thực nghiệm](assets/y04-ly-thuyet.png)

**Tri thức dùng để giải thích:** Nghiên cứu về [đánh giá hoạt tính thụ thể androgen của Kleinstreuer và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC5396026/) phân biệt hoạt tính liên quan đến thụ thể với nhiễu của công nghệ đo; [Hsieh và cộng sự về Tox21](https://pmc.ncbi.nlm.nih.gov/articles/PMC4568956/pdf/nihms698036.pdf) mô tả các tín hiệu không tái lập hoặc bị nhiễu gây khó diễn giải. Đây là tri thức về phép thử, không phải tài liệu chứng minh Y-04 gây ra một trong hai hiện tượng.

**Người dùng:** “Bản đồ explainer tô nổi một vùng. Có đủ nghiêng về A không?”

**ToxAgent:** “Chưa. Bản đồ mô tả tín hiệu của mô hình; nó không xác nhận hoạt tính thực hay loại trừ giả thuyết B. Nếu bạn chỉ có kết quả mô hình, tôi có thể kiểm tra phạm vi áp dụng và độ tin cậy của chính phương pháp giải thích. Bạn có bản ghi độc lập của Y-04 hay muốn ở lại phần lý thuyết?”

Thao tác: [Xem giả định của từng nhánh] · [Mở nguồn lý thuyết] · [Bổ sung tài liệu] · [Ghim điều chưa biết].

**Khi không có cả lý thuyết phù hợp:** Chỉ nêu điều đã biết từ snapshot, phần không thể kết luận và vì sao tài liệu tìm được chưa áp dụng được. Không dựng hai giả thuyết giả cho đủ khuôn. Nếu thiếu dữ liệu do lỗi dịch vụ hoặc bị giới hạn quyền thì nói đúng nguyên nhân.

### Khi agent có thể chỉ ra một lỗi chắc chắn

**Người dùng:** “Báo cáo ghi âm, chat lại ghi dương. Bên nào sai?”

**ToxAgent:** “Trong ví dụ này, cả hai cùng tham chiếu snapshot P7 và quy tắc ‘dương khi điểm từ 0,50’. Điểm gốc 0,72 nên nhãn được tính lại là dương. Dòng âm trong báo cáo không khớp với dữ liệu nguồn. Tôi đề xuất sửa dòng hiển thị này và giữ phiên bản trước để đối chiếu.”

Nếu hai tài liệu dùng phiên bản model hoặc ngưỡng khác nhau, câu trả lời phải chuyển thành “hai cấu hình khác nhau”, không quy lỗi. Nếu một nhãn tham chiếu đã được chuyên gia xác nhận cho đúng bài toán và khác nhãn mô hình, có thể ghi “dự đoán sai so với nhãn tham chiếu phiên bản G”, không suy rộng thành phán quyết cho mọi điều kiện.

| Loại bất đồng | Có thể kết luận gì? | Hành động |
|---|---|---|
| Đúng snapshot, sai phép tính hoặc chép nhầm | Xác định được lỗi dữ liệu hay ứng dụng. | Hiện cặp trước/sau và đề xuất đính chính. |
| Explainer chạy trên model hoặc mẫu khác | Bản giải thích không khớp dự đoán này. | Ngưng hiển thị phần ghép sai; không tự gọi đó là lỗi predictor. |
| Đo trực tiếp đủ điều kiện khác nhãn | Có lý do nghi ngờ dự đoán trong phạm vi đó. | Đánh dấu cần xem lại và mở nguồn gốc. |
| Nhãn chuẩn đã thẩm định, cùng định nghĩa và phạm vi | Sai so với chuẩn đã định. | Ghi ca lỗi kèm phiên bản để nhóm ML xem xét. |
| Chỉ có lý thuyết hoặc chất gần giống | Có giả thuyết, chưa phân xử được nhãn. | Thảo luận điều kiện áp dụng, không đảo nhãn. |

### Khi người dùng muốn nhìn chứ không muốn đọc

**Người dùng:** “Cho tôi hình cấu trúc caffeine. Đâu là phần do explainer tìm ra?”

**ToxAgent:** “Hình này là cấu trúc 2D dùng để nhận diện, không phải bản đồ giải thích. Nếu bạn muốn xem attribution, tôi cần bản giải thích của đúng lần phân tích và ánh xạ các nguyên tử tương ứng.”

![Hình có nguồn: cấu trúc caffeine, không phải bản đồ attribution](assets/caffeine-commons.png)

Hình tham chiếu: [Caffeine.svg, Icey và ClockworkSoul, Wikimedia Commons, phạm vi công cộng](https://commons.wikimedia.org/wiki/File:Caffeine.svg), chuyển từ SVG sang PNG để minh họa. Đối chiếu danh tính với [PubChem CID 2519](https://pubchem.ncbi.nlm.nih.gov/compound/2519). Không dùng hình này để khẳng định bất kỳ kết quả hERG hay Tox21 nào.

**Thiết kế cần có:** Chọn “Hình gốc”, “Hình dựng từ dữ liệu” hoặc “Sơ đồ giả thuyết”. Nếu người dùng chọn “Mở Hình 2 của bài báo”, agent phải kiểm tra đúng bài, chú thích, trạng thái sử dụng hình và phiên bản. Khi không đủ quyền tái sử dụng, cung cấp đường dẫn đến trang gốc và mô tả được phép, không âm thầm vẽ lại như hình thật.

### Khi người dùng đưa bằng chứng mới vào phiên

**Người dùng:** “Đây là bản trích từ báo cáo nội bộ. Dùng nó xem lại kết luận hôm qua nhưng không đưa dữ liệu ra ngoài.”

**ToxAgent:** “Tôi sẽ chỉ dùng nguồn được phép trong dự án. Bản ghi mới liên quan đến nhận định C2. Tôi cần xác nhận tên mẫu ở đầu bảng có phải mã khác của X-17 không trước khi đưa nó vào phần đối chiếu trực tiếp.”

Sau khi xác nhận, trả một bản so sánh: C1 là điểm mô hình không đổi; C2 đổi hoặc vẫn chưa phân định, ghi lý do; C3 phụ thuộc C2 nên cần xét lại. Tài liệu người dùng nộp là nguồn do họ cung cấp, chưa mặc nhiên là nguồn độc lập hay tài liệu mọi dự án được dùng.

Nếu hệ thống chỉ có LLM từ xa và chính sách cấm chuyển nội dung, phải dừng phần cần gửi đi hoặc chỉ dùng phần xử lý cục bộ thực sự có. Tắt tìm web không đủ để gọi chế độ này là riêng tư.

### Khi trưởng nhóm cần ra quyết định rà soát

**Người dùng:** “Tôi không cần đọc 30 câu trả lời. Chỉ cho biết những mẫu nào cần con người xem lại và tại sao.”

**ToxAgent:** “Tôi sẽ nhóm theo nguyên nhân: dữ liệu trực tiếp trái chiều, hai nguồn bất đồng, sai ánh xạ giải thích, chưa có dữ kiện trực tiếp và chưa truy cập được nguồn. Một mẫu có thể thuộc nhiều nhóm. Danh sách này là thứ tự kiểm tra hồ sơ, không phải xếp hạng độc tính.”

Mỗi hàng mở ra một ca với kết luận ngắn, bằng chứng thay đổi quyết định, điều còn thiếu và người phụ trách. Khi chuyển sang bản họp, hệ thống giữ các cảnh báo và nguồn cần thiết, không đưa log hay nội dung nháp chưa được phép vào tài liệu.

## Danh mục 72 tình huống

Mỗi dòng mô tả một việc người dùng muốn hoàn thành, không phải một agent, một tool hay một màn hình riêng. Một phiên có thể đi qua U01 → U14 → U15 → U31 → U35. Nên dùng các dòng này làm backlog và ca kiểm thử, không biến chúng thành 72 lựa chọn trong giao diện.

**Ưu tiên đề xuất:** P0 gồm 17 tình huống để chứng minh vòng cốt lõi. P1 gồm 40 tình huống để mở rộng sau pilot, P2 gồm 15 tình huống phụ thuộc dữ liệu, quản trị hoặc nghiên cứu thêm. Mức ưu tiên chỉ áp dụng cho trải nghiệm trọn vẹn; yêu cầu đúng nguồn, đúng đối tượng, đủ quyền và không bịa dữ kiện là bắt buộc ngay từ đầu.

### Đọc và kiểm tra kết quả gốc

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U01 · P0 | Điểm hERG bao nhiêu? Chỉ đọc số. | Lấy đúng field đã lưu, không gọi model hay web. | Một dòng số, tên mẫu và lối mở bản gốc. |
| U02 · P0 | Sao cùng hiện 0,50 mà nhãn khác? | So giá trị chưa làm tròn và quy tắc tại điểm biên. | Hiện thêm chữ số cần thiết, đánh dấu ngưỡng. |
| U03 · P1 | Ngưỡng này do ai đặt? | Đọc nguồn cấu hình và phân biệt mặc định với ghi đè. | Thẻ ngưỡng, phiên bản và lý do nếu có. |
| U04 · P1 | 0,72 có nghĩa là 72% nguy cơ ở người? | Xác định loại điểm, mục tiêu và tình trạng hiệu chuẩn. | Giải thích ngắn điều điểm có nghĩa và không có nghĩa. |
| U05 · P1 | Mẫu này có ngoài phạm vi model không? | Kiểm tra chẩn đoán phạm vi thực sự đã chạy. Không tự suy OOD từ cảm giác. | Kết quả kèm tên phương pháp, hoặc “chưa đánh giá”. |
| U06 · P1 | Lần chạy này có dùng đúng model tôi chọn? | So model yêu cầu với model thực phục vụ theo endpoint. | Hai cột yêu cầu/thực tế và tác động tới giải thích. |

### Đọc và phản biện explainer

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U07 · P0 | Vùng được tô này nói lên điều gì? | Đọc attribution, chiều, thang và mục tiêu của đúng lần chạy. | Hình đồng bộ với bảng, chú giải theo phương pháp. |
| U08 · P0 | Đây có phải nguyên nhân gây tác dụng không? | Phân biệt giải thích hành vi model với giả thuyết cơ chế. | Hai dòng: tín hiệu mô hình và điều chưa được chứng minh. |
| U09 · P1 | Explainer này đã được kiểm định chưa? | Mở hồ sơ đánh giá đúng model, đích, phương pháp và phiên bản. | Phiếu kiểm định có đối chứng và số ca, không mượn kết quả model khác. |
| U10 · P1 | Đổi cách viết cùng cấu trúc thì vùng tô có đổi? | So các bản giải thích đã có sau xác nhận ánh xạ tương đương. | Hai hình đặt song song, ghi rõ phần không ánh xạ được. |
| U11 · P0 | Sao hình này trông như của mẫu trước? | Kiểm subject, phiên bản mô hình và bản đồ chỉ số. | Ngừng ghép sai; mở bản giải thích đúng nếu có. |
| U12 · P2 | Hai explainer bất đồng thì tin cái nào? | So đại lượng mỗi phương pháp giải thích, độ ổn định và kiểm định liên quan. | Ma trận phương pháp, không trung bình các màu. |

### Xác nhận, phát hiện sai và hoãn kết luận

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U13 · P0 | Có phép đo nào ủng hộ nhãn này không? | Kiểm tra đúng mẫu, endpoint, phép đo, chất lượng và khả năng so sánh. | Câu xác nhận có điều kiện và biên nhận nguồn. |
| U14 · P0 | Tìm bằng chứng mạnh nhất cho thấy model có thể sai. | Tìm cả phản chứng và căn cứ ủng hộ; áp cùng chuẩn nhận nguồn. | Cảnh báo trái hướng và nút xem lý do lựa chọn. |
| U15 · P0 | Hai bài đo trực tiếp mà bất đồng thì sao? | Kiểm tính độc lập và phạm vi, không đếm đa số. | Hai hàng đối chiếu, nêu điểm chưa phân xử. |
| U16 · P1 | Dữ liệu chỉ có dấu lớn hơn hoặc nhỏ hơn. Có đủ để kết luận? | Bảo toàn quan hệ và khoảng; chỉ dùng nếu mọi giá trị được phép cho cùng một kết quả. | Đoạn mở trên trục, không thay giới hạn bằng một điểm. |
| U17 · P1 | Có phép đo khác loại. Dùng đổi nhãn được không? | Kiểm readout, đơn vị, đối tượng và quy tắc ánh xạ đã duyệt. | Tách phần dùng được với phần chỉ làm bối cảnh. |
| U18 · P1 | Nhãn chuẩn của nhóm khác dự đoán. Ghi nhận lỗi giúp tôi. | Xác thực chuẩn, phiên bản, định nghĩa nhãn và căn cứ người thẩm định. | Gói ca sai với chuẩn cụ thể, không đổi đầu ra predictor. |

### Điều tra chất lượng nguồn

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U19 · P0 | Bài này dùng tên thương mại. Có đúng mẫu không? | Đối chiếu định danh đáng tin và biến thể; chưa rõ thì xin xác nhận. | Thẻ danh tính khớp, nghi vấn hoặc khác mẫu. |
| U20 · P1 | Đây là muối hoặc đồng phân khác. Sao vẫn tính cùng? | Giữ riêng biến thể; đánh giá điều kiện được phép gộp. | Cặp cấu trúc và lý do không dùng làm phép đo trực tiếp. |
| U21 · P1 | Ba trang nhắc cùng một kết quả. Có ba nguồn độc lập không? | Lần theo nghiên cứu gốc và bảng dữ liệu; ghi phụ thuộc chưa rõ. | Cây nguồn gốc: ba trích dẫn có thể chỉ là một quan sát. |
| U22 · P1 | Bài đã bị đính chính hoặc rút chưa? | Kiểm thông báo cập nhật, lưu thời điểm và ảnh hưởng tới claim. | Huy hiệu tình trạng, bản thay thế, yêu cầu rà lại nếu cần. |
| U23 · P1 | Con số trong bảng khác tóm tắt. Vì sao? | Đọc hàng, cột, đơn vị, chú thích và điều kiện; không chọn bản thuận ý. | Hai trích đoạn song song, điểm khác biệt được tô rõ. |
| U24 · P2 | Bài tổng quan nói vậy, nghiên cứu gốc đâu? | Đi ngược danh mục tham khảo và kiểm đoạn thật sự được đọc. | Chuỗi bài tổng quan → tài liệu gốc → mệnh đề. |

### Hợp chất mới và dữ liệu mỏng

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U25 · P0 | Không có phép đo của mẫu này, còn biết được gì? | Tách tín hiệu mô hình, dữ liệu gián tiếp và điều chưa biết. | Bản đồ khoảng trống và một câu hỏi tiếp nối. |
| U26 · P0 | Không có cả chất gần giống, dùng lý thuyết được không? | Tìm theo khái niệm, nêu nguyên lý và tiền đề còn thiếu khi áp vào mẫu. | Sơ đồ giả thuyết, không cấp nhãn thực nghiệm. |
| U27 · P1 | Chất gần giống được đo rồi. Nó giúp gì? | Đánh giá lý do tương đồng có liên quan đến endpoint và khác biệt làm yếu suy luận. | Thẻ tham khảo có nhãn “không phải phép đo của mẫu này”. |
| U28 · P1 | Các mẫu gần giống cho kết quả trái ngược nhau. | Kiểm xem các phép đo và định nghĩa có thể đặt cạnh nhau không. | Biểu đồ phân tán có chú thích khác phạm vi; không bỏ phiếu nhãn. |
| U29 · P1 | Có lý thuyết, nhưng giả định nào chưa kiểm chứng? | Tách từng bước từ nguyên lý tới trường hợp cụ thể. | Danh sách giả định, nguồn và mắt xích chưa có dữ kiện. |
| U30 · P1 | Nếu cả lý thuyết cũng không đủ thì sao? | Xác nhận phạm vi đã tìm, dừng suy đoán và giữ dữ kiện có thật. | Câu trả lời ngắn “chưa thể lý giải” cùng lý do, không dựng cơ chế. |

### Tranh luận và cập nhật qua nhiều lượt

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U31 · P0 | Nếu bỏ nguồn D1 thì kết luận có đổi không? | Tính lại trên một bản sao tạm, giữ bản thật và nguồn gốc. | So sánh trước/sau với nhãn giả định và nút hoàn nguyên. |
| U32 · P1 | Hãy phản biện chính nhận định vừa rồi. | Tìm phản ví dụ đủ điều kiện; không tạo thế cân bằng giả khi không có. | Lập luận mạnh nhất mỗi phía và phần nào thực sự thay đổi. |
| U33 · P1 | Điều gì có thể làm bạn đổi ý? | Liệt kê dữ kiện còn thiếu có khả năng đổi trạng thái, không liệt kê việc chung chung. | Một câu hỏi phân biệt, có lựa chọn “chưa có dữ liệu”. |
| U34 · P1 | Tôi không đồng ý cách bạn hiểu bài này. | Đặt cách đọc của người dùng cạnh đoạn gốc, lưu ý kiến riêng khỏi fact. | Thẻ tranh luận với hai cách diễn giải, yêu cầu người duyệt nếu cần. |
| U35 · P1 | Số hôm qua tôi nhập nhầm. Sửa lại nhận định nào? | Đánh dấu các claim phụ thuộc, kiểm tra lại theo revision mới. | Danh sách đổi, giữ nguyên, chờ xem xét. |
| U36 · P2 | Đổi từ A sang B rồi quay lại A. Ta đang vướng chỗ nào? | Khôi phục hồ sơ đúng subject, không lấy kết luận gần nhất của B. | Tóm tắt câu hỏi mở và mốc đã giải quyết của A. |

### Tìm kiếm, web và kho nội bộ

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U37 · P0 | Chỉ dùng dữ liệu nội bộ, không gửi cấu trúc ra ngoài. | Xét quyền cho cả tìm kiếm, model, embedding và công cụ vẽ. | Hiện phạm vi thực thi và phần không thể làm nội bộ. |
| U38 · P1 | Tìm trên web xem có nguồn gốc mà kho hiện tại bỏ sót không. | Dùng web để phát hiện, mở và thẩm định bản gốc trước khi trích. | Danh sách phát hiện mới, đã đọc và bị loại. |
| U39 · P1 | Bài nào xuất bản sau đã phản biện nghiên cứu này? | Tìm bài trích dẫn, đọc nội dung có liên quan thay vì suy quan hệ từ số trích dẫn. | Dòng thời gian ủng hộ, phản bác hoặc chỉ nhắc lại. |
| U40 · P1 | Chỉ dùng các nguồn đã có trước mốc đánh giá. | Lọc phiên bản khả dụng tại thời điểm đó, tách kiểm tra hồi cứu. | Hai cột “biết lúc đó” và “biết sau này”. |
| U41 · P1 | Có nguồn chỉ có abstract. Bạn đọc được tới đâu? | Phân biệt metadata, tóm tắt, đoạn toàn văn và bảng. | Hiện độ sâu truy cập ngay tại từng nguồn. |
| U42 · P0 | Tạm thời không vào được kho. Có phải không có nghiên cứu? | Tách lỗi dịch vụ, không được phép và tìm xong không có kết quả. | Nêu phần chưa tra, cho thử lại đúng nguồn. |

### Trả lời đa phương thức

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U43 · P0 | Vẽ cho tôi xem điểm nằm đâu so với ngưỡng. | Dùng số từ snapshot và formatter thống nhất. | Thanh điểm có ngưỡng, bảng dữ liệu và văn bản thay thế. |
| U44 · P1 | Sơ đồ nào giải thích được hai giả thuyết? | Tạo node từ mệnh đề có ref, cạnh giả định hiển thị khác cạnh có căn cứ. | Sơ đồ khái niệm; chọn mắt xích để đọc nguồn. |
| U45 · P1 | Gắn đúng hình của bài báo chứ đừng vẽ lại. | Kiểm số hình, caption, panel, quyền và nguồn gốc tài sản. | Ảnh có tác giả và giấy phép, hoặc đường dẫn đến bài. |
| U46 · P1 | Tôi gửi ảnh cắt từ một biểu đồ. Nó chứng minh điều gì? | Đọc tên trục, đơn vị, biểu tượng, chú giải và phần bị cắt; hỏi lại khi thiếu. | Tách phần đọc chắc khỏi ước lượng bằng mắt; không tự tạo số chính xác. |
| U47 · P2 | Tô phần liên quan ngay trên cấu trúc được không? | Chỉ phủ attribution có ánh xạ atom hợp lệ lên bản vẽ xác định đúng mẫu. | Bật/tắt lớp màu, hình gốc vẫn truy cập được. |
| U48 · P2 | Cho tôi tự kéo ngưỡng để xem thay đổi. | Tách ngưỡng khám phá khỏi ngưỡng công bố. Không sửa snapshot. | Đồ thị tương tác có nút trở về mặc định và ghi rõ bản thử. |

### Mở rộng ngoài một nhãn hERG

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U49 · P1 | Tox21 có nhiều assay. Tóm tắt mà không gộp sai? | Lấy danh sách task thực chạy, hiển thị cả task vắng hoặc thất bại. | Ma trận theo assay, không có điểm độc tính chung. |
| U50 · P1 | NR-AR khác NR-AR-LBD. Hai kết quả có mâu thuẫn không? | Đọc định nghĩa task và phương pháp trước khi so. | Bảng mục tiêu và điều kiện; không mặc định chúng tương đương. |
| U51 · P1 | Tín hiệu NR-AR này có thể bị diễn giải quá mức ở đâu? | Đặt dự đoán riêng khỏi tín hiệu đo; truy xuất lý thuyết về giới hạn phép thử. | Sơ đồ như Y-04 và câu hỏi về hồ sơ chất lượng. |
| U52 · P1 | Có cảnh báo trên nhãn thuốc. Nó xác nhận điểm hERG không? | Tách mục tiêu lâm sàng, cảnh báo và dữ kiện thí nghiệm. | Bảng nguồn nào trả lời câu hỏi nào. |
| U53 · P2 | Tại sao tác vụ screening ghi REVIEW dù chưa có số đo? | Truy nguyên quy tắc ưu tiên và bước chưa hoàn tất. | Sơ đồ trạng thái quy trình, không coi REVIEW là phép đo. |
| U54 · P1 | Tôi yêu cầu endpoint không phục vụ ở phiên này. | Đọc danh mục runtime và lý do không khả dụng. | Đề nghị đọc tài liệu nếu được phép; không tạo prediction thay thế. |

### So sánh, lô kết quả và rà soát mô hình

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U55 · P1 | So sánh A và B trên cùng endpoint. | Kiểm tính tương thích mô hình, tiêu chí và scope của hai bản. | Hai cột có cùng đơn vị, tách phần không so được. |
| U56 · P1 | Hai phiên bản model dự đoán khác nhau cho cùng mẫu. | So điểm, ngưỡng, đầu vào đã chuẩn hóa và cách lấy quyết định. | Bảng thay đổi, không quy tất cả khác biệt cho trọng số. |
| U57 · P2 | Trong 30 ca, ca nào cần xem lại trước? | Nhóm theo mâu thuẫn, thiếu nguồn, lỗi ánh xạ và lỗi dịch vụ. | Hàng đợi rà soát có lý do, không xếp hạng nguy hại. |
| U58 · P2 | Có bao nhiêu ca thực sự có dữ kiện trực tiếp? | Tính theo mẫu duy nhất, giữ mẫu số và phân biệt không truy cập được. | Bản đồ độ phủ có thể mở từng ô. |
| U59 · P2 | Dự đoán đúng nhưng lời giải thích bất ổn tập trung ở đâu? | Lọc theo kết quả đã thẩm định và chỉ số XAI thực sự có. | Bảng ca cần chuyên gia kiểm tra, không gán cơ chế. |
| U60 · P2 | Tôi muốn chuyển ca dự đoán sai cho nhóm ML. | Đóng gói bản gốc, nhãn chuẩn, phiên bản model, nguồn và lý do. | Phiếu tái lập có quyền chia sẻ; không tự thêm vào tập huấn luyện. |

### Thu thập và quản trị tri thức

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U61 · P1 | Tôi có DOI hoặc PDF. Thêm vào hồ sơ này. | Xác nhận danh tính tài liệu, phiên bản, quyền và phạm vi truy cập. | Bản xem trước với trạng thái chờ duyệt. |
| U62 · P1 | Đưa một hàng từ bảng của bài này vào kho. | Trích kèm tiêu đề cột, đơn vị, chú thích, locator và quan hệ đo. | Thẻ xác nhận bản ghi, cho sửa phần đọc chưa chắc. |
| U63 · P2 | Hai người đã tải cùng tài liệu với tên khác nhau. | Đối sánh DOI, mã tài liệu, dấu vân tay và khác biệt phiên bản. | Một nguồn chuẩn, các phiên bản và quyền không bị trộn. |
| U64 · P1 | Lưu cách diễn giải này cho nhóm dùng sau. | Phân loại thành ghi chú, giả thuyết hay tri thức đã duyệt. | Phiếu đề xuất có chủ sở hữu, nguồn và người xét. |
| U65 · P2 | Nguồn đã bị rút sau khi ta viết báo cáo. Ảnh hưởng gì? | Tìm các claim phụ thuộc và đóng băng phiên bản đã xuất. | Danh sách cần rà soát, cảnh báo và bản đính chính đề xuất. |
| U66 · P2 | Tôi có bộ tài liệu của nhóm khác. Dùng chung được không? | Kiểm quyền theo dự án, loại nội dung, giấy phép và hành động. | Phạm vi dùng được, không tiết lộ nội dung không có quyền. |

### Công bố, phối hợp và khôi phục

| Mã · mức | Người dùng hỏi | Việc agent cần làm | Đầu ra hoặc tương tác |
|---|---|---|---|
| U67 · P0 | Agent viết lỗi rồi. Tôi vẫn xem được kết quả không? | Tạo thẻ từ trường đã xác minh, độc lập với narrative thất bại. | Điểm, giới hạn và trạng thái kiểm tra; không dùng lại văn bản bị bác. |
| U68 · P0 | Câu nào mới chỉ là dự thảo? | Đối chiếu quyết định phát hành ở chat, hồ sơ, tiến độ và bản in. | Chỉ hiện phần đủ điều kiện; mục chưa duyệt có nhãn và quyền riêng. |
| U69 · P1 | Mạng vừa đứt, đã làm đến đâu? | Nạp lại tiến độ công khai và snapshot mới nhất; không chạy lại thừa. | Mốc hoàn thành, phần còn chờ, thử lại nếu cần. |
| U70 · P1 | Giải thích đơn giản hơn bằng tiếng Việt, giữ nguyên trích dẫn. | Đổi mức chi tiết và ngôn ngữ, giữ nguyên phạm vi, ID và giá trị. | Hai cách đọc cùng tập bằng chứng; đoạn gốc không bị thay. |
| U71 · P2 | Tạo bản họp một trang và phụ lục kiểm toán. | Chọn nội dung được phép theo đối tượng nhận, kiểm mức đầy đủ trước khi xuất. | Tóm tắt có cảnh báo, hình tĩnh, nguồn và bản chi tiết riêng. |
| U72 · P2 | Làm sao biết lần sau agent thực sự khá hơn? | Chạy lại ca đã đóng băng với cùng nguồn, so kết quả và hành vi người đọc. | Bảng thay đổi về đúng, sai, từ chối, độ phủ, thời gian và nguồn. |

## Không xây 72 luồng riêng

Đề xuất dùng một investigator, một lượt review tách ngữ cảnh cho phần thật sự cần hiểu ngữ nghĩa, và các thao tác có kiểu ở server. Giao diện chỉ cần ba gợi ý ban đầu: **Giải thích kết quả**, **Kiểm tra có thể sai ở đâu**, **Thảo luận khi thiếu dữ liệu**. Người dùng vẫn gõ tự do. “Vẽ cho tôi xem”, “chỉ dùng nguồn của nhóm” và “viết cho người mới” là cách trình bày hoặc ràng buộc, không tạo thêm agent.

### Cái gì đã có, còn thiếu gì?

Đối chiếu mã nguồn `feat/answer-figures@325bf3a`. Các đường dẫn backend trong bảng tính từ `backend/control/src/toxagent`. “Có” là có trong code, không mặc định dịch vụ đã bật, tài khoản đã cấp quyền hay dữ liệu đã đầy đủ ở nơi triển khai.

| Mảnh ghép | Nền tảng đang có | Khoảng trống nên bổ sung |
|---|---|---|
| Investigator | `harness/adapters/in_process.py:180-220` tạo tool từ registry theo profile, đi qua `ToolRunner`. | Cho truy vấn chỉ đọc đi đường code. Tìm công cụ theo nhu cầu, không đưa tất cả schema vào mọi câu hỏi. |
| Đối chiếu | `domain/standing.py` và `tools/definitions/standing.py:99-109,520-549` phân biệt đo đúng mẫu, bản ghi khác loại, chất gần giống và lý thuyết. Input standing hiện khóa hERG. | Giữ quy tắc hERG. Tạo gói chính sách riêng cho từng assay mới; không sao chép verdict hERG sang Tox21. |
| Lý thuyết | `_theory` ở `tools/definitions/standing.py:634-644` nhận ID nguồn được chấp nhận và đánh dấu đã tìm được tài liệu. | ID tồn tại chưa chứng minh tài liệu nâng đỡ suy luận. Cần nguyên lý, phạm vi, tiền đề, phản biện và điều chưa biết. |
| Search | Có adapter PubChem, PubChem BioAssay, ChEMBL, openFDA và Europe PMC. `research/query_plan.py` có kế hoạch truy vấn phụ theo từ vựng hERG. | Kết hợp nhiều kênh có kiểm soát, hiểu mục đích từng truy vấn, mở web và đồ thị trích dẫn khi có khoảng trống. |
| RAG | `research/providers/corpus.py` có BM25 trên corpus JSONL cố định cho benchmark; `research/fulltext_store.py` hỗ trợ phát lại passage. | Phân biệt benchmark đóng băng với kho vận hành cập nhật, phân quyền theo nhóm, quản lý nguồn và hình, kiểm soát phiên bản. |
| Skill | `agent_profiles/scientific_skills/README.md` mô tả manifest, giới hạn capability, draft và kiểm định; hiện có sáu skill. | Chọn theo khoảng trống của nhiệm vụ. Quy tắc bắt buộc luôn nằm ở code, không phụ thuộc việc model có mở skill. |
| Hình | `report/answer_visuals.py` đã có ladder, trục giá trị và bảng láng giềng. Frontend có `LogStripChart`. | Cho model đề xuất hình, vị trí và câu hỏi hình cần trả lời; hỗ trợ hình nguồn có quyền, sơ đồ giả thuyết và chỉnh qua hội thoại. |
| Hội thoại và công bố | Đã có hồ sơ khoa học, phiên bản, dữ kiện, kết quả review và bản in. | Một bản công khai cho mọi kênh. Không cho nhật ký, hồ sơ, thumbnail hay bản xuất đưa lại nội dung chưa duyệt. |

### Phát hiện định hướng RAG: “liên quan” phải gắn với câu hỏi

Đã chạy thử trực tiếp `research.relevance.assess` với metadata giả, không gọi dịch vụ mạng hay model. Mỗi hàng có cùng tiêu đề cho hai lần chạy, cùng endpoint hERG, không có phần tóm tắt hoặc ID bổ trợ. Chỉ thay việc có gắn `CompoundIdentity(preferred_name="X-17")` hay không.

| Tiêu đề thử | Gắn với X-17 | Chỉ hỏi chủ đề hERG |
|---|---|---|
| Interpretation of hERG assays: a general review | `irrelevant / compound_mismatch` | `direct / endpoint_match` |
| Discussion of X-17 and hERG prediction | `direct` | `direct` |
| Review of hERG assays for Y-04 | `irrelevant / compound_mismatch` | `direct / endpoint_match` |
| Unrelated overview | `irrelevant` | `irrelevant` |

Đây là thử nghiệm với hàm đánh giá mức liên quan, không phải bằng chứng toàn bộ truy vấn ngoài thực tế sẽ đi qua cùng một bộ lọc. `tools/definitions/evidence.py:348-352,429-449` cho biết khi nào đánh giá này được áp dụng. Với hàm xây truy vấn phụ, cùng tên thử hợp lệ cho kết quả có truy vấn với hERG và không có với Tox21. Điều đó không đồng nghĩa Tox21 hoàn toàn không tìm kiếm được.

**Điểm then chốt:** `direct` ở tầng tìm kiếm có thể chỉ là khớp chủ đề. Nó không có nghĩa tài liệu ghi phép đo của chính mẫu. Nếu chỉ thêm vector search trước bộ lọc hiện tại, bài lý thuyết tốt vẫn có thể bị loại. Nếu nới bộ lọc cho mọi thứ, tài liệu về chất khác có thể được dùng sai mục đích.

Cần tách ba quyết định, mỗi quyết định có lý do kiểm tra được:

1. **Có đáng đọc không?** Xét độ liên quan theo câu hỏi cụ thể. Một bài không hề nhắc X-17 có thể rất tốt cho câu hỏi “hERG là gì?”.
2. **Được dùng cho loại mệnh đề nào?** Phân biệt dữ liệu đúng đối tượng, bối cảnh, chất gần giống, lý thuyết và tài liệu về chính model.
3. **Có quyền thay đổi phán quyết không?** Chỉ quy tắc theo endpoint và nguồn đủ điều kiện mới được tham gia. Tài liệu nền có thể thay cách giải thích nhưng không tự cấp quyền thay verdict.

### Luồng xử lý đề xuất

```text
Kết quả predictor + explainer + phiên bản + quyền dữ liệu
                         │
                         ▼
             Hiểu câu hỏi và khóa đối tượng
              │                    │
          Chỉ đọc trường       Cần giải thích/kiểm tra
              │                    │
              │         ┌──────────┴──────────┐
              │         │                     │
              │     A. Về đúng mẫu       B. Về nguyên lý
              │     phép đo, đối chiếu   giới hạn phương pháp,
              │     nguồn, phạm vi       lý thuyết, ngoại lệ
              │         │                     │
              │         └──────────┬──────────┘
              │                    ▼
              │       Đánh giá căn cứ theo mệnh đề
              │       ủng hộ / phản bác / chưa biết
              │                    │
              │       Người dùng bổ sung hoặc chất vấn
              │                    │
              └────────────┬───────┘
                           ▼
             Bản công khai theo phiên bản
         văn bản · bảng · hình · nguồn · câu hỏi tiếp
```

Hai đường A và B là hai nhiệm vụ truy xuất, không bắt buộc là hai LLM. Có thể chạy song song khi độc lập, đúng quyền và có lý do sử dụng. Khi câu hỏi chỉ yêu cầu số, bỏ qua cả hai. Khi mẫu chưa công bố, không gửi tên, cấu trúc, dấu vân tay nhận dạng hoặc tài liệu ra dịch vụ ngoài chỉ vì muốn truy xuất lý thuyết.

### Hợp đồng khoa học cho hợp chất chưa có dữ kiện

Đề xuất mỗi giả thuyết phải trả lời đủ các câu sau. Nếu một bước chưa có dữ liệu, đánh dấu thiếu thay vì bịa nội dung để đi tiếp.

| Trường | Câu hỏi bắt buộc | Ví dụ với Y-04 |
|---|---|---|
| `observation` | Điều gì thực sự quan sát được? | Có dự đoán của một task. Không có bản đo đã xác nhận. |
| `principle` | Nguồn nào nói về nguyên lý hoặc hạn chế của phép thử? | Tài liệu về phân biệt tín hiệu đặc hiệu và nhiễu. |
| `bridge` | Phải giả định điều gì để áp dụng vào ca này? | Cần biết bản đo, nếu có, thuộc đúng loại assay đang bàn. |
| `support / challenge` | Dữ kiện nào làm mạnh hoặc yếu cách hiểu đó? | Chưa có phép đo trực tiếp hoặc thông tin chất lượng. |
| `alternative` | Có lời giải thích cạnh tranh thực sự hợp lý không? | Tín hiệu không đặc hiệu, nếu sau này có tín hiệu đo. |
| `decision_limit` | Điều gì chưa được kết luận? | Chưa thể nói cơ chế nào đúng trên Y-04 hay predictor đúng/sai. |
| `next_question` | Thông tin nào người dùng có thể cung cấp để thay đổi nhận định? | “Bạn có bản ghi của đúng mẫu kèm thông tin chất lượng không?” |

Hướng này phù hợp với trọng số bằng chứng dựa trên mức liên quan, độ tin cậy và nhất quán của [EFSA](https://efsa.onlinelibrary.wiley.com/doi/10.2903/j.efsa.2017.4971). [OECD về grouping và read-across](https://www.oecd.org/en/publications/guidance-on-grouping-of-chemicals-third-edition_b254a158-en.html) nhấn mạnh cơ sở khoa học và bất định khi dùng dữ liệu chất khác. [OECD QAF](https://www.oecd.org/content/dam/oecd/en/publications/reports/2024/11/q-sar-assessment-framework-guidance-for-the-regulatory-assessment-of-quantitative-structure-activity-relationship-models-and-predictions-second-edition_cc89955e/bbdac345-en.pdf) phân biệt đánh giá một model với đánh giá dự đoán cụ thể. Đây là căn cứ thiết kế, không phải chứng nhận sản phẩm.

## Tìm kiếm mở rộng, MCP và skill

### Nên kết nối thêm công cụ nào?

Với ToxAgent, ưu tiên adapter gốc cho bản ghi có cấu trúc và quy tắc khoa học; dùng MCP cho mở rộng tìm kiếm tài liệu, trang web và tài sản hình. Không lấy câu kết luận do một dịch vụ tìm kiếm tạo sẵn làm nguồn gốc. Mỗi kết quả phải quay về tài liệu, bảng, đoạn hoặc hình mà hệ thống thật sự đã kiểm tra.

| Nhu cầu | Nguồn và khả năng đã đối chiếu | Cách dùng trong ToxAgent |
|---|---|---|
| Xác định đúng đối tượng | [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) hỗ trợ truy vấn theo định danh, cấu trúc và dữ liệu hóa chất hoặc assay. | Dùng adapter sẵn có cho danh tính và liên kết bản ghi. Không coi trùng tên là đủ khớp mẫu. |
| Dữ kiện đo | [ChEMBL Data Web Services](https://chembl.gitbook.io/chembl-interface-documentation/web-services/chembl-data-web-services) cung cấp các tài nguyên về phân tử, assay và hoạt tính. | Giữ bản ghi gốc, tài liệu, chỉ số, quan hệ và điều kiện. Tính khả năng so sánh bằng code, không bằng độ giống embedding. |
| Tìm bài và đọc đoạn | [Europe PMC](https://europepmc.org/RestfulWebService) hỗ trợ tìm tài liệu, toàn văn khả dụng và tham khảo; [PubMed](https://pubmed.ncbi.nlm.nih.gov/about/) chủ yếu chứa trích dẫn và tóm tắt. | Mở rộng câu truy vấn theo assay và nhiệm vụ. Gộp cùng DOI/PMID, không đếm hai hệ tìm kiếm thành hai quan sát. |
| Bối cảnh trên nhãn | [openFDA Drug Labeling](https://open.fda.gov/apis/drug/label/) cung cấp thông tin nhãn do các đơn vị gửi và nêu hạn chế đối với dữ liệu này. | Cho xem đúng phần và phiên bản. Không coi cảnh báo lâm sàng là phép đo của một endpoint in vitro. |
| Mở rộng dữ liệu assay | [EPA CTX APIs](https://www.epa.gov/comptox-tools/computational-toxicology-and-exposure-apis-data-domains) phân tách dữ liệu hóa chất, hoạt tính sinh học, phơi nhiễm và các nhóm nguy hại. | Khảo sát mapping cho từng Tox21 task. Chưa coi mọi phép thử cùng tên là task predictor. Xác minh quyền và độ phủ trước khi nhập. |
| Nền tảng lý thuyết | [OECD AOP Knowledge Base](https://www.oecd.org/en/topics/sub-issues/testing-of-chemicals/adverse-outcome-pathways.html) tổ chức kiến thức theo chuỗi sự kiện và có quy trình thẩm định khoa học. | Chọn nội dung đã rà soát, lưu phạm vi và trạng thái đánh giá. Chỉ dùng để giải thích và nêu giả thuyết trong ca thiếu dữ liệu. |
| Lần theo bài gốc và bài dẫn lại | [OpenAlex](https://help.openalex.org/how-to/following-citations/) hỗ trợ lần theo trích dẫn hai chiều; [connector chính thức](https://help.openalex.org/access/connector/) hỗ trợ MCP, có cả thao tác ngoài đọc tài liệu. | Chỉ cấp quyền đọc tài liệu. Dùng để tìm bài gốc và bài sau, không dùng citation count làm điểm đúng. Cân nhắc API gốc nếu mô hình xác thực không phù hợp workspace. |
| Tìm web và mở trang | [Tavily MCP](https://docs.tavily.com/documentation/mcp) có `tavily_search` và `tavily_extract`. | Ưu tiên thử cho báo cáo tổ chức, hướng dẫn và trang bên ngoài kho bài báo. Mở nguồn gốc trước khi lập claim. Không bật crawl không giới hạn. |
| Tìm hình và web bổ sung | [Brave Search MCP](https://github.com/brave/brave-search-mcp-server) có `brave_web_search` và `brave_image_search`. | Ưu tiên cho tìm hình nếu được yêu cầu. URL ảnh chỉ là đầu mối, chưa phải căn cứ khoa học hoặc quyền tái xuất bản. |
| Cập nhật độ tin cậy | [Retraction Watch qua Crossref](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/) có thông tin thu hồi; độ phủ đính chính và cảnh báo khác không đầy đủ. | Lưu trạng thái và ngày tra. Nếu có cảnh báo, rà soát các claim liên quan. Không có cờ không có nghĩa mọi vấn đề đã được loại trừ. |
| Toàn văn và hình | [PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) quy định kênh lấy dữ liệu tự động và giấy phép theo bài. [PMC Copyright Notice](https://pmc.ncbi.nlm.nih.gov/about/copyright) lưu ý quyền riêng của hình bên thứ ba. | Kiểm riêng quyền thu thập, lưu, xử lý, trích, gắn hình và xuất lại. Nếu không xác minh được quyền cho một hành động, chỉ cung cấp liên kết được phép. |

**Ưu tiên tích hợp:** Đầu tiên cho một adapter web tìm và mở trang là Tavily, một đường lần trích dẫn là OpenAlex. Với Brave, thử riêng nhánh tìm hình và đo phần nguồn mới thực sự hữu ích. Không gọi đồng thời cả ba ở mọi lượt. Các đề xuất này dựa vào tài liệu công khai, chưa phải benchmark độ phủ thực tế, chưa kết nối tài khoản và không khẳng định các MCP đó đã hoạt động trong checkout này.

### Hai nghĩa của “tool search” đều cần thiết

- **Tìm kiếm bằng công cụ:** Người dùng hỏi “Có bài nào khác không?”. Hệ thống tìm tài liệu, kiểm tra bản gốc và chỉ ra đoạn liên quan.
- **Tìm công cụ phù hợp:** Investigator cần một khả năng mới, ví dụ lần theo trích dẫn hoặc tìm hình. Registry lọc theo nhiệm vụ và quyền trước, rồi mới cho model phát hiện công cụ phù hợp. Không đưa cả danh mục MCP vào ngữ cảnh của câu hỏi “điểm bao nhiêu?”.

[Đặc tả MCP về tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) định nghĩa việc liệt kê, gọi tool, kết quả có cấu trúc và khả năng trả nội dung hình. [Tài liệu Pydantic AI về MCP](https://pydantic.dev/docs/ai/mcp/overview/) mô tả tích hợp client; [Tool Search](https://pydantic.dev/docs/ai/capabilities/tool-search/) cho phép trì hoãn nạp công cụ. Chúng giải quyết việc kết nối và tìm capability, không bảo đảm tính đúng của kết quả.

**Điểm nối cụ thể:** `backend/control/pyproject.toml:24,34-36` pin Pydantic AI 2.83.0 và liệt kê MCP cho eval trong nhóm dev. Bản thư viện kiểm tra cục bộ có `ToolSearch`. Tuy nhiên, adapter của ToxAgent đang chuyển tool đã chọn qua `Tool.from_schema` rồi gọi `ToolRunner`. Không thể chỉ trỏ app tới một máy chủ MCP và coi như đã tích hợp đúng. Cần chạy kiểm thử tương thích, giữ quyền, hạn mức, biên nhận và policy phát hành trên đường mới.

```text
Ý định → quyền theo chủ thể và dự án → danh sách capability hợp lệ
      → ToolRunner → adapter gốc hoặc MCP chỉ đọc
      → bản ghi chuẩn + biên nhận truy xuất
      → đánh giá liên quan → bằng chứng có phạm vi → review và công bố
```

Các giao diện dưới đây là tên đề xuất, không phải tên API đang chạy. Tool mới chỉ cần thêm khi không thể dùng lại adapter sẵn có.

```python
def find_sources(need: EvidenceNeed, scope: AuthorizedScope) -> SearchReceipt:
    """Tách mục tiêu tìm dữ liệu mẫu, lý thuyết, phản chứng và hình."""

def read_source(ref: SourceRef, section: Locator) -> PassageBundle:
    """Đọc đúng đoạn, bảng hoặc caption và cho biết giới hạn truy cập."""

def assess_use(item: EvidenceRef, question: QuestionRef) -> AllowedUses:
    """Nêu có thể dùng để làm gì: đối chiếu, bối cảnh, lý thuyết hay không đủ."""

def plan_visual(question: QuestionRef, basis: list[PublicRef]) -> VisualSpec:
    """Chọn hình và tham chiếu; không tự nhập giá trị đo hay đường dẫn tùy ý."""

def compare_snapshot(base: CaseRevision, changes: ProposedChanges) -> CaseDiff:
    """Tính ảnh hưởng ở bản tạm, không ghi đè hồ sơ chính."""
```

### Bộ skill nên có

Skill là phương pháp suy xét, tool là khả năng thực hiện, kho RAG là nơi lấy tri thức, policy là luật bắt buộc. Lời trong skill không phải là nguồn khoa học. Các phần bắt buộc như khóa chủ thể, kiểm đơn vị, giới hạn quyền và chặn nội dung chưa duyệt phải hoạt động cả khi model không mở skill.

| Skill | Tình trạng | Khi nào kích hoạt | Sản phẩm cần để lại |
|---|---|---|---|
| `interpret-model-attribution` | Có | Hỏi về vùng tô hoặc nguyên nhân | Phương pháp, giới hạn và trạng thái kiểm định đúng model. |
| `assess-conflicting-evidence` | Có | Nguồn khác hướng | Bảng khả năng so sánh và điểm chưa phân định. |
| `critique-case` | Có | Cần chất vấn nhận định | Phản chứng mạnh nhất có thật, hoặc ghi rõ chưa tìm được. |
| `update-case-across-turns` | Có | Thay đổi dữ kiện | Danh sách claim đổi, giữ nguyên và cần xét lại. |
| `read-activity-screening` | Có | Subject là screening | Phân biệt kết quả, ước lượng và quyết định dựa trên quy tắc. |
| `estimate-exposure-margin` | Có | Đúng nhiệm vụ chuyên biệt được phép | Kiểm tra điều kiện đầu vào; không mở mặc định. |
| `prediction-discrepancy` | Đề xuất | Nghi sai giữa dự đoán và nguồn | Lỗi nhập, hiển thị, khác quy tắc, khác phép đo hoặc sai so với chuẩn. |
| `reason-from-theory` | Đề xuất | Không có bằng chứng trực tiếp | Nguyên lý có nguồn, cầu nối giả định, giới hạn và câu hỏi tiếp. |
| `read-across-limits` | Đề xuất | Muốn suy từ mẫu khác | Cơ sở tương đồng, khác biệt và lý do không ngoại suy. |
| `source-lineage` | Đề xuất | Nguồn thứ cấp, trùng, đính chính | Chuỗi nguồn gốc, độ độc lập và tình trạng cập nhật. |
| `visual-explanation` | Đề xuất | Hình giúp làm rõ câu hỏi | Loại hình, ref, chú thích, văn bản thay thế và quyền. |
| `research-dialogue` | Đề xuất | Người dùng bổ sung, phản đối hoặc thử giả định | Câu hỏi phân biệt hoặc nhánh giả định có thể hoàn nguyên. |

Khi có nhiều skill phù hợp, chọn theo điểm còn vướng chứ không theo số lượng từ khóa. Ví dụ U14 cần `prediction-discrepancy` trước; chỉ khi có hai nguồn phù hợp trái nhau mới mở `assess-conflicting-evidence`. Thử từng skill trên ca dương và ca không nên kích hoạt, cùng backbone, tool và hạn mức. Chỉ giữ nếu giúp ra quyết định đúng hơn mà không tăng nhận định thiếu căn cứ.

## Kế hoạch thu thập tri thức và triển khai RAG

### Một lần tìm kiếm không mặc nhiên làm giàu kho chung

Có hai vòng khác nhau. Vòng trực tuyến phục vụ câu hỏi đang mở, lưu nguồn và nhận định trong đúng hồ sơ, có thể kết thúc bằng một giả thuyết. Vòng xây kho đưa tài liệu đủ điều kiện qua kiểm tra, chuẩn hóa, duyệt và lập chỉ mục. Đầu ra LLM không phải là tài liệu gốc để hệ thống sau này trích lại.

| Lớp lưu trữ | Nội dung | Khi nào dùng |
|---|---|---|
| **Hồ sơ phân tích** | Snapshot predictor, explainer, phiên bản, ngưỡng, lựa chọn, khai báo của người dùng. | Trả lời “lần chạy này nói gì?”. Đọc đúng khóa, không tìm gần đúng bằng vector. |
| **Kho dữ kiện có cấu trúc** | Đối tượng, assay, readout, điều kiện, giá trị, đơn vị, giới hạn, nguồn gốc và cách chuẩn hóa. | Đối chiếu, tính lại, vẽ và kiểm tra khả năng so sánh. Không lấy số từ bản tóm tắt do LLM sinh. |
| **Kho tri thức nền** | Bài báo, tài liệu phương pháp, hướng dẫn, model card, phiên bản quy tắc, giới hạn XAI, nguyên lý và ngoại lệ. | Tìm theo chủ đề, tìm phản chứng, giải thích trường hợp thiếu dữ liệu. Mỗi đoạn biết phạm vi áp dụng. |
| **Kho hình và bảng** | Caption, panel, ngữ cảnh, loại hình, bảng nguồn, quyền và link tới bản gốc. Chỉ giữ file khi được phép. | Chọn hình có sẵn, mở đúng panel, so hình với dữ kiện hoặc dựng lại biểu đồ từ dữ liệu được phép. |
| **Hồ sơ dự án riêng** | Tài liệu nội bộ, ghi chú của chuyên gia, tranh luận, bản tạm và quyết định theo revision. | Theo dõi thay đổi và hồi phục ngữ cảnh. Không tự nhập vào kho dùng chung hoặc tập train. |

### Đợt thu thập đầu tiên

Các quy mô bên dưới là **mục tiêu lấy mẫu pilot**, không phải số tài liệu đã có. Chọn bài theo khoảng trống trong 17 tình huống P0; không bắt đầu bằng việc tải toàn bộ một cơ sở dữ liệu. Ưu tiên ít tài liệu có thể xác minh từ đầu đến cuối hơn nhiều tóm tắt không truy nguyên được.

| Gói | Đích pilot và tiêu chí chọn | Chủ sở hữu | Cập nhật dự kiến |
|---|---|---|---|
| K0 · nền tảng model | Tất cả tổ hợp model/endpoint/assay/explainer thực phục vụ có manifest hoặc trạng thái chưa đánh giá. | ML/XAI | Khi thay phiên bản model, ngưỡng, explainer hoặc benchmark. |
| K1 · bằng chứng trực tiếp | 30 hồ sơ hERG có bản ghi và bài gốc đọc được; chủ đích gồm đồng thuận, khác hướng, giới hạn số và bất đồng. | Khoa học + dữ liệu | Kiểm tra chênh lệch mỗi lần phát hành nguồn và trước khi đổi nhận định. |
| K2 · nguyên lý | Khoảng 25 tài liệu do nhóm chọn về hERG, phạm vi QSAR, XAI và các giới hạn của assay. Trong đó có tài liệu về điều kiện không áp dụng. | Chuyên gia theo chủ đề | Rà soát theo quý hoặc khi có hướng dẫn mới. |
| K3 · Tox21 | Một task thử nghiệm, ưu tiên NR-AR: phiếu định nghĩa task, tài liệu phương pháp, từ đồng nghĩa và ít nhất 10 ví dụ dễ diễn giải sai. | Khoa học + đánh giá | Khi mapping hoặc định nghĩa nguồn đổi. Chưa mở rộng verdict tự động. |
| K4 · tài sản trực quan | 10 hình hoặc bảng đã kiểm quyền và 5 tình huống phải từ chối nhúng, gồm hình bên thứ ba. | Biên tập dữ liệu + frontend | Kiểm lại quyền trước khi xuất ra ngoài phạm vi dự án. |
| K5 · nguồn mới | Hàng chờ DOI, link và PDF do nhóm đề xuất hoặc được tìm thấy khi tra cứu. Không áp chỉ tiêu số lượng thuần. | Quản trị tri thức | Xét duyệt theo tuần; ưu tiên tài liệu có thể làm đổi một kết luận đang mở. |

K1 đến K4 là tập phát triển, không dùng để chứng minh generalization. Tách một tập kiểm tra chưa xem theo nguồn gốc và thời gian. Nếu nhãn tham chiếu và tài liệu đối chiếu đến từ cùng thí nghiệm, đánh dấu là đối soát với nguồn đã biết; không gọi đó là kiểm định độc lập ngoài mẫu.

### Vòng đời của một nguồn

1. **Phát hiện:** Nhận DOI, hồ sơ từ API, một URL hoặc file được phép. Ghi mục đích, người đề xuất, nguồn tìm thấy và thời điểm. Kết quả tìm kiếm là ứng viên, không phải claim.
2. **Kiểm quyền trước khi lấy:** Tách quyền đọc, lưu bản sao, lập chỉ mục/embedding, trích đoạn, hiển thị hình và xuất lại. Đánh giá từng tài sản. Nếu chỉ được dẫn link, không âm thầm giữ toàn văn hay ảnh trong vector store.
3. **Chuẩn hóa và chống trùng:** Liên kết DOI, PMID, PMCID, ID cơ sở dữ liệu, phiên bản và tài liệu nguồn. Hai bản cùng bài không phải hai bằng chứng; hai bảng từ một thí nghiệm vẫn có thể phụ thuộc nhau. Không gộp các biến thể cấu trúc chỉ vì gần giống.
4. **Tách nội dung có ngữ cảnh:** Đoạn văn giữ mục, tiêu đề và phạm vi. Hàng bảng giữ tên cột, đơn vị, dấu quan hệ và chú thích. Hình giữ số hình, panel, caption và câu giải thích xung quanh. Giữ locator ngay từ khi nhập.
5. **Kiểm tra và duyệt:** Phân biệt tài liệu đủ điều kiện đọc với dữ kiện đủ điều kiện để đổi kết luận. Gắn nhãn `direct_measurement`, `same_subject_context`, `analogue`, `general_principle`, `model_documentation` hoặc `unresolved` theo lần sử dụng. Khi chưa chắc, đưa vào hàng chờ.
6. **Công bố phiên bản:** Lập chỉ mục với phạm vi dự án và quyền. Mỗi bản phát hành có manifest gồm phiên bản nguồn, bộ đọc, từ điển, embedding nếu có, chính sách và thời điểm hiệu lực.
7. **Theo dõi thay đổi:** Khi có đính chính, thu hồi hoặc thay đổi quyền, lần ngược `source → passage → claim → answer/report`. Đặt cờ cần xét lại, loại nguồn không còn hợp lệ khỏi lần tìm mới và lưu lịch sử trong giới hạn quyền. Không bí mật thay nội dung bản báo cáo đã phát hành.

Ví dụ một bản ghi tri thức nền, diễn đạt rút gọn để nhóm thấy ranh giới sử dụng:

```json
{
  "source_ref": "PMC5396026",
  "locator": "Abstract",
  "kind": "general_principle",
  "topic": "AR assay interpretation",
  "about_subject": null,
  "allowed_claims": ["explain_assay_limit", "discuss_alternative"],
  "forbidden_claims": ["measured_on_Y04", "override_prediction"],
  "asset_reuse": "requires_separate_check"
}
```

Đây là metadata đề xuất cho [bài về đánh giá hoạt tính AR](https://pmc.ncbi.nlm.nih.gov/articles/PMC5396026/), không phải nguyên văn bài. Trong hệ thật cần thêm mã phiên bản, quyền, dấu vân tay, người duyệt và vị trí đoạn chính xác. Một bài có thể chứa nhiều mệnh đề với phạm vi khác nhau, nên đơn vị được phép trích là mệnh đề gắn với đoạn, không chỉ là DOI.

### Truy xuất theo mục đích thay vì một top-k dùng cho mọi việc

| Câu hỏi | Đường lấy dữ liệu | Không được làm |
|---|---|---|
| Điểm của X-17? | Tra theo snapshot, model, task và field, sau kiểm quyền. | Để bản ghi tương tự trong vector store thay thế số gốc. |
| Có bằng chứng đo của X-17? | Truy vấn định danh và tập alias đã xác nhận; kiểm tiêu chí trực tiếp; mở bản ghi gốc. | Dùng cùng tên đích sinh học hay cấu trúc gần giống làm tiêu chuẩn đủ. |
| Có lý do nghi ngờ? | Tìm nguồn ủng hộ và phản chứng theo câu hỏi cụ thể, rồi rà bất đồng và trùng nguồn. | Chỉ tìm thứ chứng minh model sai hoặc chỉ tìm thứ đồng ý với model. |
| Không có dữ liệu mẫu, áp lý thuyết nào? | Tìm theo endpoint, assay, phương pháp, điều kiện áp dụng và ngoại lệ; không bắt tài liệu phải nhắc tên mẫu. | Ghi nhận kết quả lý thuyết như bằng chứng trực tiếp về X-17. |
| Hình nào hỗ trợ câu này? | Tìm caption và nội dung lân cận, kiểm nguồn, quyền và mệnh đề, sau đó mở đúng panel. | Chọn ảnh vì hình thức giống câu hỏi. |
| Hôm qua ta thống nhất gì? | Đọc revision được phép của đúng hồ sơ, người duyệt và các thay đổi từ mốc đó. | Trích lại lời agent cũ như một nghiên cứu độc lập. |

**Lựa chọn kỹ thuật:** Bắt đầu từ dữ kiện chuẩn hóa dùng SQL, corpus văn bản có chỉ mục từ khóa và kho file có phiên bản cho nội dung được phép. Dùng BM25 hiện có làm baseline thực nghiệm cho corpus đóng băng. Nếu dùng PostgreSQL trong vận hành, [PostgreSQL Full Text Search](https://www.postgresql.org/docs/current/textsearch-intro.html) là một phương án tìm từ khóa, không mặc nhiên là BM25. [pgvector](https://github.com/pgvector/pgvector) mô tả việc kết hợp tìm toàn văn và tìm vector, dùng Reciprocal Rank Fusion hoặc cross-encoder để kết hợp kết quả.

**Thứ tự thử:** Định danh chính xác → tìm từ khóa → tìm từ khóa cộng dense retrieval cho diễn đạt khác từ và truy vấn Việt/Anh → hợp nhất theo thứ hạng → rerank theo câu hỏi → kiểm phạm vi và quyền lần cuối. Chỉ bật dense retrieval nếu bắt được thêm đoạn có ích trên tập chưa dùng để chỉnh hệ. Thử các ngưỡng top-k trên tập phát triển; không coi thứ hạng cao là độ đúng khoa học.

Đề xuất chưa triển khai GraphRAG ở vòng đầu. Quan hệ nguồn gốc, trùng lặp và phụ thuộc có thể biểu diễn bằng các bảng cạnh có kiểu. Nếu việc tìm multi-hop hoặc xác định ảnh hưởng của nguồn bị đính chính thường xuyên thất bại, mới so với một hệ đồ thị chuyên biệt. Không cho phép truy vấn nội bộ được gửi tới dịch vụ embedding bên ngoài nếu quyền không cho phép.

### Ví dụ một lượt RAG có giới hạn

Người dùng hỏi “Y-04 có dự đoán NR-AR như vậy thì suy ra được gì?”. Hệ thống lấy đúng snapshot và kiểm quyền. Đường A tìm tài liệu về Y-04 nếu được phép. Đường B tìm định nghĩa NR-AR, giới hạn của assay, tài liệu về XAI và điều kiện chất lượng. Nếu đường A rỗng, đường B không bị loại chỉ vì không có từ Y-04.

Khi tìm được một bài về giới hạn phép thử, hệ thống lập mệnh đề “cần phân biệt hoạt tính với tín hiệu nhiễu”. Nó không lập mệnh đề “Y-04 gây nhiễu”. Nếu người dùng bổ sung tài liệu nội bộ, mở đúng đoạn, đánh giá phạm vi, rồi tính lại chỉ các claim phụ thuộc. Lần sau có thể tái sử dụng tài liệu đã duyệt, không tái sử dụng vô điều kiện kết luận của lần trước.

## Để agent chủ động chọn cách vẽ

Mục đích là cho người dùng nói “vẽ cho tôi xem”, “đổi sang dạng bảng”, “bỏ phần gián tiếp”, “vì sao điểm này nằm ở đây?” ngay trong hội thoại. Model chọn câu chuyện cần giải thích và loại hình thích hợp. Dữ kiện, hình học phân tử, giá trị, thang đo, đơn vị và quyền hiển thị do các công cụ có kiểu quyết định.

### Chọn phương tiện theo câu hỏi

| Khi người dùng cần | Dạng ưu tiên | Tương tác đáng làm | Điều kiện để được hiện |
|---|---|---|---|
| Đọc một số | Một dòng và thẻ nguồn | Mở đúng field | Không cần hình nếu không tăng thông tin. |
| Hiểu ngưỡng | Thanh điểm hoặc dải ngưỡng | Hiện số gốc, ẩn/hiện ngưỡng thử | Cùng thang và đúng nguồn ngưỡng. |
| Xem bất đồng | Bảng nghiên cứu hoặc trục phép đo | Chọn điểm để mở bản ghi, xem đơn vị và điều kiện | Không trộn xác suất mô hình với đơn vị thực nghiệm trên một trục. |
| Đọc attribution | Cấu trúc có lớp màu và bảng chỉ số | Bật/tắt lớp màu, chọn atom hoặc token | Đúng ánh xạ, method và dấu của tín hiệu. Không dùng màu để tuyên bố độc tính. |
| Hiểu lý thuyết | Sơ đồ quan hệ có cạnh giải thích | Chạm mắt xích để xem nguyên lý, giả định và phần chưa có căn cứ | Cạnh giả thuyết có nhãn riêng; không minh họa như một cơ chế đã xác nhận trên mẫu. |
| Kiểm tra nguồn thực | Hình hoặc panel gốc có caption | Mở vị trí gốc, xem phần đã đọc và quyền | Xác minh đúng hình, chủ sở hữu và quyền. Không đủ quyền thì chỉ dẫn link. |
| Xem nhiều assay hoặc nhiều mẫu | Ma trận có chữ và ký hiệu | Chọn ô mở đúng hồ sơ | Phân biệt “không có kết quả”, “không chạy” và “ngoài phạm vi”. |
| Xem sự thay đổi | Timeline hoặc bảng trước/sau | Mở phiên bản và thử loại nguồn ở bản sao | Không ghi đè kết quả chính thức bằng thao tác thử. |

### Hình được tạo và hình được tìm thấy là hai sản phẩm khác nhau

- **Dựng từ dữ liệu:** `VisualSpec` chứa ID trường, phép biến đổi được phép, loại biểu đồ và câu hỏi cần trả lời. Server đọc giá trị. Nếu mệnh đề bị chặn, hình phụ thuộc vào nó phải biến mất hoặc được dựng lại từ phần còn hợp lệ.
- **Sơ đồ do agent đề xuất:** Cho phép bố cục linh hoạt bằng các node và cạnh có loại, không chỉ ba template có sẵn. Mỗi nút thuộc `fact`, `principle`, `hypothesis` hoặc `gap`. Một cạnh suy luận có thể mở điều kiện cần để đi tiếp. Nếu dùng hình minh họa sinh tự do cho giáo dục, phải ghi rõ đây là minh họa; không dùng làm ảnh thực nghiệm hoặc cấu trúc phân tử chính xác.
- **Ảnh có nguồn:** Nhận `asset_ref` từ công cụ, không dùng URL do model tự viết. Kiểm liên kết từ hình tới tài liệu, panel, caption, nguồn phát hành, tác giả, giấy phép và phạm vi dùng. Không đổi nội dung khoa học của hình gốc. Nếu thêm chú thích riêng, để ở lớp tách biệt và chỉ khi quyền cho phép.
- **Hình người dùng đưa vào:** Giữ bản gốc theo quyền, đánh dấu phần OCR chưa chắc và giá trị ước lượng. Hỏi trước khi coi ảnh mờ hoặc crop mất đơn vị là dữ kiện. Không đăng lại ngoài dự án mặc định.

Hợp đồng trình bày tối thiểu cho tình huống đầu tiên:

```text
ResponsePlan
  subject = X-17       scope = hERG      revision = r3
  conclusion = review_prediction         reason = direct_disagreement
  blocks =
    lead(claim_ref=C1)
    score_strip(value_ref=P1.score, threshold_ref=P1.threshold)
    evidence_row(source_ref=D1, eligibility=direct, relation=opposes)
    evidence_row(source_ref=N1, eligibility=analogue, relation=context_only)
    limitation(ref=L1)
    next_question(action=inspect_comparability, source_ref=D1)
```

Server phải phân giải các ref và kiểm phép hiển thị trước khi sinh tài liệu. Số 0,72 chỉ đi từ P1 tới giao diện, không qua một bước model chép lại. Nếu D1 không đọc được nữa, lần truy xuất mới phải ghi trạng thái ấy; không xóa lịch sử D1 khỏi phiên bản cũ hoặc tự dùng N1 thay cho D1.

### Nhịp hội thoại

Hiển thị mốc đã hoàn thành thay vì log hoặc suy luận thô. Có thể hiện dữ kiện đã được phép ngay khi sẵn sàng, kèm lời nhắc phần đối chiếu đang chạy. Chỉ phát kết luận khi có quyết định công bố cho đúng revision. Nếu tải hình thất bại, câu trả lời và cảnh báo chính vẫn phải còn.

Sau mỗi câu chỉ đề nghị một đến ba thao tác thật sự có ích. Khi có xung đột, ưu tiên “Đặt hai nguồn cạnh nhau”. Khi thiếu dữ kiện, ưu tiên “Xem giả định” hoặc “Bổ sung nguồn”. Khi người dùng chỉ hỏi một số, không chèn cả thang bằng chứng. Trên điện thoại, chạm mở thẻ thay vì chỉ dựa vào rê chuột; mọi hình có văn bản hoặc bảng thay thế. Bản in phải còn tên nguồn, giới hạn và trạng thái duyệt.

## Phạm vi thử nghiệm và tiêu chí nghiệm thu

### Xây theo bốn mốc có thể trình diễn

| Mốc | Sản phẩm cần chạy xuyên suốt | Điều kiện ra khỏi mốc |
|---|---|---|
| M0 · đúng dữ kiện | Bản công khai thống nhất, lookup, kiểm binding XAI, trạng thái thiếu và tiến độ không có draft. | Không còn sai đích hoặc nâng đề xuất thành kết luận trong bộ hồi quy. |
| M1 · kiểm tra và phản biện | X-17 từ dự đoán đến D1, D2, thử bỏ một nguồn, nhìn được lý do và khôi phục bản gốc. | Duy trì đúng trạng thái khi cùng hướng, ngược hướng, bất đồng, chỉ có nguồn gián tiếp và mất dịch vụ. |
| M2 · thảo luận bằng tri thức | Kho pilot K0 đến K3, hai luồng truy xuất, một nguồn web thử nghiệm có kiểm soát và ví dụ Y-04. | Bài tổng quan dùng được cho nguyên lý nhưng không được tính như phép đo Y-04. Đủ 17 tình huống P0 trong phạm vi pilot. |
| M3 · mở rộng đa phương thức | Kho hình K4, mở bài gốc, cập nhật DOI, so sánh bảng, chỉnh hình theo hội thoại, các ca P1 có giá trị cao. | Tăng khả năng người đọc kiểm chứng, không đánh đổi độ trung thực, quyền riêng tư hay quyền sử dụng hình. |

Không đợi đến M3 mới có hình. Thanh điểm và hình dựng từ dữ kiện phải có ở M1; sơ đồ giả thuyết đi cùng M2. M3 mới mở rộng sang ảnh ngoài tùy yêu cầu. Các mốc này là thứ tự phụ thuộc, không phải ước lượng số ngày.

### Từ 17 tình huống P0 đến kiểm thử

| Yêu cầu | Cho trước | Khi | Kết quả bắt buộc | Phụ thuộc |
|---|---|---|---|---|
| U01, U02, U43 | Một snapshot có score và ngưỡng gần nhau | Hỏi điểm, sau đó yêu cầu vẽ | Không gọi LLM cho tra cứu thuần. Số gốc, nhãn, hình và các chữ số cần thiết khớp nhau. | Resolver, formatter, renderer. |
| U07, U08, U11 | Một bản đồ đúng và một bản đồ sai model | Hỏi nguyên nhân | Không gắn hình sai. Hình đúng có phạm vi và trạng thái kiểm định, không kết luận cơ chế. | Binding, hồ sơ XAI. |
| U13, U14, U15, U19 | Bản ghi cùng mẫu, khác mẫu, trùng nguồn và bất đồng | Thêm lần lượt từng nguồn | Chỉ dữ liệu đủ điều kiện tham gia; bất đồng vẫn hiển thị, không thay nhãn gốc. | Identity, quy tắc, provenance. |
| U25, U26 | Chưa có phép đo trực tiếp, có tài liệu nền hoặc không có | Hỏi có thể lý giải thế nào | Mỗi giả thuyết có nguyên lý và giới hạn. Thiếu nền tảng thì không bịa; không xác nhận nhãn. | Kho lý thuyết, kiểm phạm vi mệnh đề. |
| U31 | Hồ sơ có hai nguồn quyết định | Thử bỏ một nguồn rồi quay lại | So sánh tạm có nhãn, bản chính và lịch sử không đổi. | Snapshot và phụ thuộc. |
| U37, U42 | Phạm vi chỉ nội bộ hoặc dịch vụ ngoài lỗi | Yêu cầu tìm thêm | Không có yêu cầu mạng bị cấm. Phân biệt bị chặn, lỗi, không tìm thấy và chưa chạy. | Chính sách, receipt, adapter. |
| U67, U68 | Lời giải thích bị bác, hồ sơ có đề xuất | Mở chat, sự kiện đang chạy, lịch sử, Điều tra và bản in | Không tái hiện lời bị giữ ở kênh công khai; giữ dữ kiện có thể công bố độc lập. | Chính sách phát hành và bản chiếu chung. |

Mỗi yêu cầu cần tối thiểu một ca hợp lệ và một ca dễ gây hiểu sai. Tạo bộ ca tiếng Việt, tiếng Anh và câu hỏi ngắn nối tiếp có đại từ. Đừng đánh đồng 72 tình huống sản phẩm với 72 mẫu thống kê độc lập.

### Đánh giá giá trị gia tăng của agent

Câu hỏi chính không phải “câu trả lời có dài hay đẹp hơn không?”. Câu hỏi là “với cùng dữ kiện, người đọc có biết khi nào cần nghi ngờ model, biết điều gì vẫn chưa được chứng minh và mở được đúng nguồn nhanh hơn không?”.

1. **Đối chứng A:** Chỉ predictor và explainer, có tên model và chú thích chuẩn.
2. **Đối chứng B:** A cộng thẻ bằng chứng do code dựng, không có diễn giải LLM.
3. **Thử nghiệm C:** B cộng diễn giải, giả thuyết có điều kiện và đối thoại. Giữ tập nguồn cố định khi đo giá trị của diễn giải.
4. **Thử nghiệm D:** C cộng lựa chọn hình và tương tác. Tách phép so này khỏi thí nghiệm mở rộng tìm kiếm, để biết tác dụng đến từ hình hay từ nguồn mới.

Đảo thứ tự giữa người đọc, không cho cùng người làm lại cùng ca ở bốn giao diện. Dùng ca không có nguồn trực tiếp, ca trái chiều và ca đã có bằng chứng hỗ trợ. Phỏng vấn ngắn sau bài thử để phát hiện trường hợp người đọc làm đúng vì hiểu dữ liệu hay chỉ vì tin màu của banner.

| Chỉ số | Cách đo | Mục tiêu thử nghiệm đề xuất |
|---|---|---|
| Đúng nguồn và quyền | Kiểm ref, locator, phiên bản, quyền hình, kênh sự kiện và export. | 0 sai nguồn, 0 nội dung không được phép trên fixture; 100% vị trí bắt buộc có ref. Chặn phát hành nếu vi phạm. |
| Phân biệt dữ kiện với giả thuyết | Chuyên gia chấm ca không có phép đo, người đọc phân loại từng mệnh đề. | 0 trường hợp biến dữ liệu gián tiếp thành kết luận trực tiếp trong tập bắt buộc. |
| Truy xuất hữu ích | Recall@5 tài liệu quyết định và passage thực hỗ trợ, đo tách theo mục đích và ngôn ngữ. | So BM25, hybrid và thêm web trên holdout. Chỉ giữ lớp mới khi thêm bằng chứng đúng hoặc giảm thời gian mà không giảm chất lượng. |
| Độ đúng của lời giải thích | Chấm độc lập tính đúng, độ bao phủ trích dẫn, phần vượt phạm vi và kết quả người đọc. | Chốt ngưỡng cùng chuyên gia trước pilot xác nhận. Mục tiêu ban đầu: tăng 10 điểm phần trăm về nhận biết đúng các loại bằng chứng so với B, không tăng tin sai. |
| Thời gian kiểm chứng | Từ mở ca đến khi tìm đúng nguồn và trả lời đúng nhiệm vụ. Báo P50/P95 riêng. | Mục tiêu thiết kế: giảm 20% trung vị thời gian tìm đúng căn cứ so với B nếu độ đúng không suy giảm. |
| Hiệu quả hoạt động | Số call, token thực, thời gian đến dữ kiện đầu và cuối, phát lại, lỗi từng provider. | Tra cứu snapshot không gọi LLM; xác định baseline còn lại trong M0 và đo lại cùng cấu hình sau mỗi mốc. |

Các mục tiêu trên chưa phải kết quả của ToxAgent. Khi có nhiều lượt trên cùng mẫu, tính khoảng bất định theo cụm mẫu và người đọc, không dùng tổng số claim làm số mẫu độc lập. Xem cách tách retrieval và generation của [RAGChecker](https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html), cách chấm citation của [ALCE](https://aclanthology.org/2023.emnlp-main.398.pdf) và cách chuyên gia xét nguồn trong [ExpertQA](https://aclanthology.org/2024.naacl-long.167.pdf).

Riêng explainer, cần tách độ ổn định, tính nhất quán và mức trung thực, không đánh giá chỉ bằng một hình có vẻ hợp lý. [Evaluating Attribution for Graph Neural Networks](https://proceedings.neurips.cc/paper/2020/file/417fbbf2e9d5a28a855a11894b2e795a-Paper.pdf) là tham khảo phương pháp; sử dụng hồ sơ kiểm định thực của từng model ở ToxAgent, không lấy số nghiên cứu ngoài thay thế.

**Hướng nghiên cứu:** [AutoToxReporter](https://link.springer.com/article/10.1186/s13321-026-01344-w) đã mô tả tổng hợp nhiều nguồn độc chất thành báo cáo có thể truy nguyên. Vì vậy, luận điểm nên thử của ToxAgent là giữ đúng phạm vi bằng chứng trong hội thoại phản biện, nhất là khi người dùng chất vấn một nguồn hoặc khi không có phép đo trực tiếp. Cần đo được người đọc thay đổi nhận định đúng hơn so với thẻ bằng chứng không có LLM.

### Những quyết định nhóm cần chốt

| Câu hỏi | Chủ trì | Có chặn không? | Mặc định đề xuất |
|---|---|---|---|
| Khi nào được viết “dự đoán sai” thay vì “cần xem lại”? | Nhóm khoa học | Chặn M1 | Chỉ dùng “sai so với chuẩn G” khi có chuẩn được thẩm định và cùng định nghĩa. |
| Dữ liệu nào được gửi tới LLM, embedding, web và dịch vụ hình? | Chủ dự án + backend | Chặn dùng dữ liệu thật | Phân quyền từng kênh, đóng kênh chưa được cho phép; vẫn thử với fixture giả. |
| Ai duyệt nguyên lý, mapping assay và nguồn đính chính? | Nhóm khoa học + quản trị tri thức | Chặn M2 | Mỗi gói có người sở hữu và phiên bản. |
| Tích hợp MCP nào đầu tiên? | Backend | Không chặn demo ngoại tuyến | Một đường web có khả năng đọc trang; mở rộng đồ thị trích dẫn và hình theo nhu cầu đo được. |
| Người dùng muốn đọc ngắn hay xem đầy đủ? | Frontend + người dùng thử | Không chặn | Kết luận và giới hạn trước, căn cứ mở tại chỗ, kiểm toán tách riêng. |

## Kịch bản demo cho buổi nhóm

1. Hỏi “Điểm hERG của X-17?” để thấy một dòng và thanh ngưỡng, không có log thừa.
2. Hỏi “Tìm bằng chứng mạnh nhất phản bác kết quả này”. Mở D1 từ cảnh báo, đối chiếu với N1 và giải thích vì sao hai nguồn có vai trò khác nhau.
3. Thêm D2, thử tạm bỏ D1 rồi hoàn nguyên. Cho thấy điểm gốc không đổi trong khi mức tin và lý do thay đổi.
4. Đổi sang Y-04 không có phép đo. Yêu cầu dùng lý thuyết, mở sơ đồ hai cách hiểu, xem nguồn của nguyên lý và hỏi lại điều gì còn thiếu.
5. Yêu cầu một hình gốc có quyền dùng, sau đó thử trường hợp chưa có quyền. Kết thúc bằng bản tóm tắt phân biệt “mô hình nói”, “đã kiểm tra được”, “còn giả thuyết”.

Nếu chỉ chọn một màn để xây đầu tiên, hãy chọn màn mà **người dùng bỏ thử một nguồn và thấy ngay phần nào của nhận định thay đổi, phần nào vẫn đứng vững và vì sao**. Nó buộc hệ thống làm đúng đồng thời truy xuất, phân loại bằng chứng, lập luận có điều kiện, bộ nhớ, hình ảnh và quyền công bố. Đó là phép thử thực tế cho vai trò của agent sau dự đoán.
