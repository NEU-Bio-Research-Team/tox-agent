# ToxAgent | Sổ kiểm chứng truy xuất K1 đến K5

Ngày 31/12/2026, checkout `feat/answer-figures@5ffcf7b`, dữ liệu `2026-12-30-seed1`. Tài liệu này kiểm tra đường đi từ kết quả tìm kiếm tới đúng đoạn mà người dùng mở lại được. Các phép thử chỉ dùng dữ liệu đã đóng gói, công cụ của control plane, fixture, SQLite và bộ câu hỏi phát triển. Không gọi model, predictor thật, dịch vụ tìm kiếm hay cơ sở dữ liệu đang phục vụ.

## Đọc kết quả thế nào

- **Tìm đúng tài liệu**: kiểm tra định danh tài liệu hoặc tiêu chí khớp mềm đã có trong `evals/search/gold.jsonl`. Không chứng minh đoạn văn trả lời được câu hỏi.
- **Đọc lại đúng đoạn**: đối chiếu `passage_id` mong đợi với bản ghi của phiên, locator và đoạn mà tool đọc thực trả. Không suy từ một DOI khớp rằng mọi đoạn của bài đều đã được đọc.
- **Dẫn chính xác**: kiểm tra locator bằng chính `EvidenceSpanV2`, không dùng một regex tự viết. Một locator trượt không đồng nghĩa không thể trích ở cấp `citation_ids`; một locator qua không chứng minh nội dung hỗ trợ mệnh đề.
- **Đối chiếu độc lập**: chỉ kiểm tra tính bất biến và khả năng phân biệt nguồn của mã hiện tại. Không sử dụng các ca thử để kết luận đúng sai về một thuốc hay để ước lượng lỗi ngoài thực tế.

Các khối Python sau độc lập, chạy từ `backend/control` với `PYTHONPATH=src:.`, `PYTHONHASHSEED=0` và `.venv-test/bin/python -B`. Để chạy liên tiếp đúng các khối kiểm chứng từ thư mục gốc của checkout, dùng lệnh sau khi đã đọc mã trong tài liệu. Khối kiểm tra giới hạn cột chạy cuối vì nó cài bộ kiểm tra của test suite trong tiến trình hiện tại.

```bash
(
  cd backend/control || exit 1
  notebook=../../docs/internal/audit/agent-layer-2026-12-31/knowledge-retrieval.md
  awk '/^```python$/{p=1;next} /^```$/{p=0} p{print}' "$notebook" |
    env -u TOXAGENT_TEST_DATABASE_URL -u TOXAGENT_REQUIRE_POSTGRES \
      PYTHONHASHSEED=0 PYTHONPATH=src:. .venv-test/bin/python -B -
)
```

## Kiểm kê và hợp đồng trích dẫn

`load_packaged()` kiểm hash và validate manifest. Bảng đếm dòng theo gói, không cộng thành số công trình độc lập; cùng một bài có thể xuất hiện ở nhiều gói. K0 sinh động từ catalogue của predictor, không thuộc phép đo này.

| Gói | Dòng nguồn | Đoạn | Qua `EvidenceSpanV2` bằng locator gốc | Điều cần lưu ý |
|---|---:|---:|---:|---|
| K1 | 4 | 4 | 0 | Dữ liệu giả; không phải mẫu thực. |
| K1R | 96 | 166 | 0 | 135 đoạn theo cặp chất và tài liệu, 31 đoạn tổng hợp. 13/31 chất có hơn 5 đoạn; 7/31 có hơn 8. |
| K2 | 28 | 28 | 28 | Đều là `abstract`, 22 nguồn có `store_copy=link_only`. |
| K3 | 4 | 17 | 0 | 4 overview, 1 protocol và 12 ví dụ do người xây gói soạn. |
| K4 | 8 | 14 | 0 | 14 caption, không phải toàn bộ 22 tài sản. |
| K5 | 15 | 229 | 0 | Có một locator 120 ký tự. |
| Tổng | 155 | 458 | 28 | 430 không qua, trong đó 426 nếu loại 4 đoạn giả K1. |

Cả sáu manifest đều `proposed`. K4 có 3 tài sản thật có tệp cho phép nhúng theo bộ quyết định hiện tại, 14 tài sản thật chỉ trả liên kết, 5 fixture từ chối nhúng. Cùng kết quả vật lý cho `project_view` và `export` trên bộ này không chứng minh hai hành động có cùng quyền.

```python
from collections import Counter
from pydantic import ValidationError
from toxagent.knowledge import load_packaged, decide_display
from toxagent.knowledge.packs import PACKAGED_DIR
from toxagent.validation.answer.draft_wire import EvidenceSpanV2

def fits(p):
    try:
        EvidenceSpanV2(evidence_id="evd_" + "a"*32, locator=p.locator)
    except ValidationError:
        return False
    return True

packs = load_packaged()
for k in packs:
    pid = k.manifest.pack_id
    print(pid, k.manifest.approval.status, len(k.sources), len(k.passages),
          "span_ok", sum(map(fits, k.passages)), "kinds", Counter(p.kind.value for p in k.passages),
          "store", Counter(s.rights.store_copy.value for s in k.sources))
    print("over_80", [(p.passage_id, len(p.locator)) for p in k.passages if len(p.locator) > 80])
    if pid == "K1R":
        n = Counter(p.about_subject for p in k.passages)
        print("document refs", len({p.source_ref for p in k.passages if p.kind.value == "direct_measurement"}))
        print("subjects", len(n), "over_5", sum(v > 5 for v in n.values()),
              "over_8", sum(v > 8 for v in n.values()))
    if pid == "K4":
        for purpose in ("project_view", "export"):
            print(purpose, Counter((k.source(a.source_ref).origin,
                decide_display(a, k.source(a.source_ref), file_root=PACKAGED_DIR/pid,
                               purpose=purpose).mode.value) for a in k.assets))
```

## Tìm theo mục đích trên bộ câu hỏi phát triển

`evals/search/run.py` vốn đo các kênh ngoài. Phép dò này chỉ tái dùng `load_gold`, `first_rank` và cách đối chiếu định danh, gọi `knowledge.retrieve` trực tiếp với `purpose=principle`. Không dùng K0, không để LLM viết lại câu hỏi, không truyền topic hoặc danh tính. Bộ này không đo K1, khả năng tìm đúng panel K4 hay chất lượng trả lời cuối.

Bản tiếng Việt ở đây là 30 diễn đạt thủ công theo cùng ý và thứ tự với bộ tiếng Anh, không phải 30 mẫu độc lập mới. Các mã `p` có đích PMID/PMCID, `a` có đích AID, `s` chỉ yêu cầu tên miền và một từ trong tiêu đề. Tính Hit@k trên tối đa năm đoạn, không gộp trùng trước khi chấm baseline. MRR@5 bằng trung bình nghịch đảo hạng đầu tiên, không thấy trong năm đoạn tính 0.

Các thử nghiệm thay đổi cách xếp hạng chỉ diễn ra trong RAM. `title` thêm nhan đề vào văn bản để tính điểm, không dùng chuỗi sửa đổi này làm trích dẫn. `title_cap2` lấy tối đa 20 ứng viên nội bộ, giữ tối đa hai đoạn cho mỗi tài liệu rồi cắt năm; đây không phải gọi tool với `limit=20`. Khóa nhóm nguồn là DOI, sau đó PMID, nếu không có thì `source_ref`. `terms` bổ sung các cụm Việt–Anh do người viết chọn sau khi xem các lỗi. Không dùng ID đích để lọc gói.

### Kết quả

| Nhóm | Biến thể | Hit@1 | Hit@5 | MRR@5 | Không thấy trong năm đoạn |
|---|---|---:|---:|---:|---|
| Bài báo EN | Mặc định | 19/20 | 19/20 | 0,950 | p03 |
| Bài báo EN | Thêm tiêu đề | 19/20 | 20/20 | 0,960 | Không |
| Bài báo EN | Tiêu đề + giới hạn 2 | 19/20 | 20/20 | 0,967 | Không |
| Bài báo VI | Mặc định | 12/20 | 15/20 | 0,675 | p03, p06, p09, p15, p17 |
| Bài báo VI | Thêm tiêu đề | 14/20 | 15/20 | 0,725 | p03, p06, p09, p15, p17 |
| Bài báo VI | Tiêu đề + giới hạn 2 | 14/20 | 15/20 | 0,725 | p03, p06, p09, p15, p17 |
| Bài báo VI | Chỉ thêm thuật ngữ | 13/20 | 17/20 | 0,742 | p03, p06, p17 |
| Bài báo VI | Tiêu đề + giới hạn 2 + thuật ngữ | 16/20 | 18/20 | 0,842 | p03, p06 |
| PubChem AID EN | Mặc định | 3/4 | 4/4 | 0,875 | Không |
| PubChem AID VI | Mặc định | 1/4 | 4/4 | 0,625 | Không |
| PubChem AID VI | Tiêu đề + giới hạn 2 + thuật ngữ | 3/4 | 4/4 | 0,875 | Không |
| Trang cơ quan EN | Mặc định | 4/6 | 5/6 | 0,708 | s01 |
| Trang cơ quan VI | Mặc định | 4/6 | 5/6 | 0,750 | s01 |
| Trang cơ quan VI | Tiêu đề + giới hạn 2 + thuật ngữ | 5/6 | 5/6 | 0,833 | s01 |

Đây là thử nghiệm tìm tài liệu đích đã biết, không phải Recall@5 của mọi bằng chứng có ích. Đặc biệt, tiêu chí trang cơ quan chỉ là khớp mềm; `s01` nhắm tới tài liệu OECD chưa lấy được trong lần dựng K5. Một kết quả nhìn thấy trước khi ghi SQL có thể vẫn không đọc được sau đó, như `s02`.

| Tình huống | Quan sát | Hàm ý |
|---|---|---|
| `p03`, EN | Mặc định cả 5 đoạn thuộc cùng một tài liệu EPA. Thêm tiêu đề đưa đúng PMID 27933809 lên hạng 5; giới hạn hai đoạn đưa lên hạng 3. | Chỉ đa dạng hóa khi cần nhiều nguồn. Không cắt đoạn cùng nguồn khi người dùng đang đọc sâu đúng một tài liệu. |
| `Giới hạn của phép thử NR-AR là gì?` | Không topic: đứng đầu là K5 FDA về QT. `NR-AR` trả rỗng; `nr_ar` trả 5 ví dụ do người soạn viết. | Chuẩn hóa alias, tra phiếu assay bằng khóa trước khi xếp hạng ví dụ. |
| `Dữ liệu hiệu chuẩn cho mô hình` | Mặc định 5/5 thuộc K5; `topics=["calibration"]` trả `K2:arXiv1706.04599:abstract`. | Cần phân biệt câu hỏi về khái niệm với thông số của model đang phục vụ. |
| `hiệu chuẩn xác suất` | Khi vẫn lọc `calibration`, chỉ dùng tiếng Việt trả rỗng; thêm `probability calibration` thì tìm được bài K2. | Lọc topic chỉ làm hẹp tập ứng viên, không tự bổ sung từ tiếng Anh vào truy vấn. |
| `Hình 2 của PMID 26811972` | Tìm `principle` bằng nguyên văn trả rỗng dù có `K4:PMID26811972:f2`. | Tìm theo ID và nhãn hình thay vì cố cải thiện BM25 bằng thêm từ. |

Vì người viết biết đích và đã xem lỗi trước khi thêm thuật ngữ, không dùng chênh lệch này để tuyên bố hiệu quả ngoài mẫu. Không suy ra lợi ích độc lập của giới hạn hai đoạn trên tiếng Việt. Cần thử trên câu hỏi tự nhiên của người khác, tách họ nguồn và chấm đúng cả đoạn hỗ trợ.

### Mã tái lập

```python
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from evals.search.run import load_gold, pmcids_by_pmid, first_rank
from toxagent.knowledge import load_packaged, retrieve, Purpose
from toxagent.knowledge.glossary import fold

vi = """Stress tế bào hay độc tế bào có thể làm một phép thử Tox21 trông như có hoạt tính giả không?
Khi phân tích dữ liệu sàng lọc định lượng thông lượng cao của Tox21 thì xử lý nhiễu thế nào?
Mô hình con đường thụ thể androgen xây dựng từ nhiều phép thử thông lượng cao
Dữ liệu hERG và điện sinh lý tiền lâm sàng liên quan thế nào đến kéo dài QT trên lâm sàng?
Tổng quan về kênh kali hERG và loạn nhịp tim
Đề xuất của nhóm chuyên gia về cách đánh giá nguy cơ gây loạn nhịp sau nghiên cứu QT toàn diện
Cập nhật tiến độ đánh giá toàn diện nguy cơ gây loạn nhịp in vitro CiPA
Cấu trúc kênh kali hERG ở trạng thái mở qua kính hiển vi điện tử lạnh
Mô hình tính toán dự đoán chất chẹn kênh hERG
Biến thiên dữ liệu sàng lọc kênh ion thông lượng cao và ý nghĩa với an toàn tim mạch
So sánh các cách xác định miền áp dụng của mô hình QSAR
Thực hành tốt khi xây dựng và kiểm định mô hình QSAR
Chia tập theo thời gian thay vì kiểm định chéo ngẫu nhiên để ước lượng khả năng dự đoán tương lai
Vì sao đường precision-recall hữu ích hơn ROC khi dữ liệu mất cân bằng?
Hợp chất phát huỳnh quang gây nhiễu kết quả sàng lọc thông lượng cao
Chất ức chế luciferase đom đóm gây dương tính giả trong phép thử gen báo cáo
Bộ lọc cấu trúc con để nhận diện chất gây nhiễu nhiều phép thử và thường xuyên cho kết quả dương
Hướng dẫn thực hành tốt khi suy từ chất gần giống để đánh giá an toàn hóa chất
Sàng lọc thư viện Tox21 10K tìm chất chủ vận và đối kháng thụ thể estrogen alpha bằng dòng tế bào luciferase và beta-lactamase
Mô hình hóa hồ sơ hóa chất Tox21 10K để dự đoán độc tính in vivo
Mô tả phép thử chủ vận thụ thể androgen Tox21 dùng dòng tế bào MDA-kb2 và luciferase
Tóm tắt phép thử chủ vận thụ thể androgen Tox21 dùng beta-lactamase và HEK293
Tóm tắt phép thử đối kháng thụ thể androgen Tox21 trên dòng MDA kèm kiểm tra khả năng sống của tế bào
Tóm tắt phép thử đối kháng thụ thể androgen Tox21 dùng GeneBLAzer beta-lactamase
Hướng dẫn OECD về phép thử chuyển hoạt thụ thể androgen được chuyển nạp ổn định
Hướng dẫn ICH S7B về đánh giá tiền lâm sàng tình trạng chậm tái cực thất
Dữ liệu phép thử Tox21 trên bảng tra cứu hóa chất CompTox của EPA
Chương trình Tox21 sàng lọc thông lượng cao các hóa chất môi trường và thuốc
Hướng dẫn FDA E14 đánh giá kéo dài khoảng QT trên lâm sàng
Mô hình con đường thụ thể androgen trong chương trình sàng lọc chất gây rối loạn nội tiết của EPA""".splitlines()
gold = load_gold()
ids = pmcids_by_pmid()
assert [q["id"] for q in gold] == [f"{a}{i:02}" for a,n in (("p",20),("a",4),("s",6))
                                 for i in range(1,n+1)]
assert len(gold) == len(vi)
packs = load_packaged()
titled = [replace(k, passages=tuple(replace(p, text=k.source(p.source_ref).title+" "+p.text)
                                   for p in k.passages)) for k in packs]
def top(pool, query, cap):
    hits = retrieve(pool, Purpose.PRINCIPLE, query, limit=20 if cap else 5).hits
    counts, kept = Counter(), []
    for h in hits:
        key = h.source.doi or h.source.pmid or h.source.source_ref
        if cap and counts[key] >= 2:
            continue
        counts[key] += 1
        kept.append(h)
    return kept[:5]
def rank(hits, q):
    view = [SimpleNamespace(identifier=h.source, canonical_url=h.source.url, title=h.source.title)
            for h in hits]
    return first_rank(view, q["targets"], ids) or 0

extra = {
    "chu van":"agonist", "doi khang":"antagonist", "hoat tinh gia":"false positive",
    "hieu chuan":"calibration", "xac suat":"probability", "kenh ion":"ion channel",
    "chan kenh":"channel blocker", "tim mach":"cardiac", "loan nhip":"arrhythmia proarrhythmia",
    "tien lam sang":"preclinical", "tai cuc that":"ventricular repolarization",
    "huong dan":"guidance", "thu vien":"library", "chat gay nhieu":"interference compound",
    "sang loc":"screening", "thong luong cao":"high throughput", "con duong":"pathway",
    "chat uc che":"inhibitor", "huynh quang":"fluorescence", "cau truc con":"substructure",
    "kiem dinh cheo":"cross validation", "chia tap theo thoi gian":"time split",
    "mo hinh tinh toan":"in silico", "chat chen":"blocker", "kha nang song":"viability",
    "thu the estrogen":"estrogen receptor",
}
def vi_expand(q):
    normalized = " "+fold(q)+" "
    return q+" "+" ".join(en for phrase,en in extra.items() if " "+phrase+" " in normalized)

for variant, pool, cap in [("baseline", packs, False), ("title", titled, False),
                           ("title_cap2", titled, True), ("terms", packs, False),
                           ("title_cap2_terms", titled, True)]:
    for lang, texts in [("EN", [q["query"] for q in gold]), ("VI", vi)]:
        if variant.endswith("terms"):
            if lang == "EN":
                continue
            texts = [vi_expand(q) for q in texts]
        groups = {"p":{}, "a":{}, "s":{}}
        for q, text in zip(gold, texts, strict=True):
            hits = top(pool, text, cap)
            groups[q["id"][0]][q["id"]] = rank(hits, q)
            if q["id"] == "p03" and lang == "EN":
                print(variant, "p03", [h.passage.passage_id for h in hits])
        for g, d in groups.items():
            ranks = list(d.values())
            print(variant, lang, g, "n",len(d),"@1",ranks.count(1),"@5",sum(r>0 for r in ranks),
                  "MRR5",round(sum(1/r for r in ranks if r)/len(d),3),
                  "miss", [q for q,r in d.items() if not r])
for q, topics in [
    ("Giới hạn của phép thử NR-AR là gì?", []),
    ("Giới hạn của phép thử NR-AR là gì?", ["NR-AR"]),
    ("Giới hạn của phép thử NR-AR là gì?", ["nr_ar"]),
    ("Dữ liệu hiệu chuẩn cho mô hình", []),
    ("Dữ liệu hiệu chuẩn cho mô hình", ["calibration"]),
    ("hiệu chuẩn xác suất", ["calibration"]),
    ("hiệu chuẩn xác suất probability calibration", ["calibration"]),
    ("Tox21 qHTS artifacts", ["tox21"]),
    ("Hình 2 của PMID 26811972", []),
]:
    result = retrieve(packs, Purpose.PRINCIPLE, q, topics=topics)
    print(q, topics, [h.passage.passage_id for h in result.hits], result.empty_reason)
```

## Đọc lại một bài xuất hiện ở hai gói

Ca nhỏ dùng [bài có PMID 26811972 và Hình 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC4777217/). Đầu tiên hỏi đoạn K2, sau đó hỏi caption K4, rồi đọc lại ID của kết quả thứ hai. Đây là handler thật với SQLite trong RAM và provider giả; không phải benchmark model hoặc kiểm thử giao diện.

```python
import asyncio
from datetime import datetime, timezone, timedelta
from tests.integration.test_evidence_relations_wiring import rig, ACTOR
from tests.support.research import FullTextStubProvider, StubResearchProvider
from toxagent.persistence.sql.database import Database
from toxagent.tools.registry import ToolContext
from toxagent.tools.bootstrap import build_registry
from toxagent.application.investigation.knowledge_service import KnowledgeBase

async def two_hits():
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.create_schema()
    try:
        session, run, _ = await rig(db)
        for provider in (None, StubResearchProvider(), FullTextStubProvider()):
            reg = build_registry(db, None, None, research_provider=provider,
                                 knowledge_base=KnowledgeBase.packaged())
            print(type(provider).__name__, [t.name for t in reg.visible_for("decision_support_literature")])
        ctx = ToolContext(session.id, run.id, ACTOR, "decision_support",
                          datetime.now(timezone.utc) + timedelta(minutes=5))
        async def call(name, **args):
            tool = reg.get(name)
            return (await tool.handler(ctx, tool.input_model(**args))).model_view
        x = await call("search_knowledge", purpose="principle", query="Tox21 profiling",
                       topics=["in_vivo_prediction"])
        y = await call("search_knowledge", purpose="principle",
                       query="activity distribution Tox21 10 K library screened", topics=["figure"])
        a = next(i for i in x["results"] if i["passage_id"] == "K2:PMID26811972:abstract")
        b = next(i for i in y["results"] if i["passage_id"] == "K4:PMID26811972:f2:caption")
        rec = await call("get_evidence_record", evidence_id=b["evidence_id"])
        page = await call("read_evidence_text", evidence_id=b["evidence_id"], locators=[b["locator"]])
        print("same ID", a["evidence_id"] == b["evidence_id"], "hits", a["locator"], b["locator"],
              "got", rec["knowledge_use"]["pack_id"], rec["knowledge_use"]["locator"],
              "text", page["text_access"], "matches", page["total_matching"],
              "unknown", page.get("unknown_locators"), "external fetches", provider.fetches)
    finally:
        await db.dispose()

asyncio.run(two_hits())
```

**Quan sát:** Hai hit trả cùng `evidence_id`. Hit thứ hai hứa `figure:f2`, nhưng `get_evidence_record` trả `K2 / abstract`. Mở `figure:f2` nhận 0 đoạn khớp dù trạng thái là `full_text_retrieved`; stub không được gọi. Trong cấu hình không có research provider, profile nghiên cứu không gắn mẫu chỉ còn `search_knowledge` và `submit_grounded_answer`. Với provider chỉ biết search, có `get_evidence_record` nhưng chưa có `read_evidence_text`; với stub hỗ trợ toàn văn, có đủ năm tool.

Quan sát thứ nhất bắt nguồn từ `domain/evidence.py::SourceIdentifier.dedupe_key`, `application/investigation/knowledge_service.py::register_hits` và `tools/definitions/knowledge.py`. Khóa DOI được dùng để tái sử dụng bản ghi trước khi xét đoạn; model view lại ghép locator của hit mới với ID cũ. Quan sát thứ hai do `tools/bootstrap.py` và `tools/definitions/evidence.py::build` quyết định. Đó là các cấu hình thử, không phải tuyên bố môi trường public đang chạy cấu hình nào.

## Phép thử tích lũy nhiều đoạn trong một phiên

Phép thử cố ý đăng ký toàn bộ gói tĩnh vào cùng một phiên theo thứ tự của bộ nạp, bỏ qua bước chọn top-k và khóa chủ thể của một lượt thông thường. Đây là cách kiểm tra khóa lưu trữ khi một bài có nhiều đoạn, nhiều chất hoặc nhiều vai trò. SQLite ở khối này không cài giới hạn độ dài, để đo riêng lỗi đồng nhất; phép thử cột thực hiện sau.

```python
import asyncio
from collections import Counter, defaultdict
from datetime import datetime, timezone
from tests.integration.test_evidence_relations_wiring import rig
from toxagent.knowledge import load_packaged, Hit
from toxagent.application.investigation.knowledge_service import register_hits
from toxagent.application.investigation.evidence_text import text_not_read
from toxagent.persistence.sql.database import Database

async def sweep():
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.create_schema()
    try:
        session, run, _ = await rig(db)
        hits = [Hit(p, k.source(p.source_ref), k.manifest.pack_id, k.manifest.version,
                    k.manifest.approval.approved, 1.0) for k in load_packaged() for p in k.passages]
        groups, mismatch, depth = defaultdict(list), Counter(), Counter()
        async with db.unit_of_work() as u:
            for purpose in ("about_subject", "principle"):
                part = [h for h in hits if bool(h.passage.about_subject) == (purpose == "about_subject")]
                out = await register_hits(u, session_id=session.id, run_id=run.id, hits=part,
                                          purpose=purpose, now=datetime.now(timezone.utc))
                for h, rec in out:
                    groups[rec.id].append(h)
                    if h.passage.passage_id != rec.provider_record_id:
                        mismatch[h.pack_id] += 1
            await u.commit()
        async with db.unit_of_work() as u:
            for eid, group in groups.items():
                if group[0].pack_id == "K2":
                    rec = await u.evidence.get(eid, session_id=session.id)
                    tx = await u.evidence_text.get(eid, session_id=session.id)
                    depth[(group[0].passage.locator, tx.state, text_not_read(rec, tx),
                           len(tx.passages), tx.truncated)] += 1
        print("hits, IDs, mismatched",len(hits),len(groups),mismatch)
        print("multi-subject groups",sum(len({h.passage.about_subject for h in g})>1
                                        for g in groups.values()))
        print("K2 (locator, state, not_read, passage_count, truncated)", depth)
    finally:
        await db.dispose()

asyncio.run(sweep())
```

**Quan sát:** 458 đoạn tạo ra 380 ID; 78 lần `provider_record_id` khác đoạn yêu cầu, gồm 64 ở K1R và 14 ở K4. Có 16 nhóm ID chứa hơn một chủ thể trong phép thử này. Con số 78 phụ thuộc thứ tự nạp và thiết kế thử; không phải ước lượng số câu trả lời sai, cũng không chứng minh có lộ dữ liệu giữa hai người dùng.

Cả 28 đoạn K2 chỉ là abstract, nhưng trạng thái lưu đều là `full_text_retrieved`, `text_not_read=False`, đúng một đoạn và `truncated=False`. Chỗ cần tách là độ sâu tài liệu, đoạn đã lưu và phần lượt chạy đã xem. Cờ tải thành công không chứng minh đã đọc toàn văn.

## Một bài, hai kết quả và thứ tự dòng

Dùng hai giá trị giả trong fixture của bộ test. Hai dòng cùng origin và cùng molecule nhưng khác giá trị, không phải hai bản sao y hệt. Ca đối chứng chỉ khác origin hoặc chỉ lặp chính giá trị cũ.

```python
from dataclasses import replace
from tests.unit.test_standing import BLOCKER, here, assess
from toxagent.domain.standing import Rung

a, b = [replace(here(ref, v, origin="same-doc"), molecule="same-parent")
        for ref, v in (("A", "0.5"), ("B", "40"))]
for rows in ([a,b], [b,a], [a,replace(b,origin="doc2")], [a,replace(a,ref="A2")]):
    y = assess(BLOCKER, rows)
    print([(r.ref,r.origin) for r in rows], y.verdict.value,
          [r.ref for r in y.rung(Rung.MEASURED_HERE).findings])
```

**Quan sát:** `[A,B]` cho `corroborated` và chỉ giữ A; `[B,A]` cho `defer` và chỉ giữ B. Khác tài liệu cho `undetermined` và giữ cả hai; lặp A giữ một dòng như kỳ vọng. `domain/standing.py::_dedupe` hiện giữ dòng đầu theo `(origin, molecule)`. Đây là phép thử hàm thuần, không phải kết luận đã có ca người dùng bị tác động. Không nên đưa thêm hàng K1R vào quy tắc này trước khi thử cả hoán vị, hàng lặp, bất đồng trong cùng tài liệu và what-if.

## Giới hạn độ dài khi lưu K5

Mô phỏng bằng kiểm tra độ dài của repo `tests/support/column_lengths.py`, không phải PostgreSQL thật. Dùng đúng truy vấn `s02` trong gold và cùng giới hạn năm đoạn. Việc tìm ra đúng trang không bảo đảm có thể đăng ký kết quả vào phiên.

```python
import asyncio
from datetime import datetime, timezone, timedelta
from sqlalchemy.exc import StatementError
from tests.support import column_lengths
from tests.integration.test_evidence_relations_wiring import rig, ACTOR
from tests.support.research import FullTextStubProvider
from toxagent.persistence.sql.database import Database
from toxagent.tools.bootstrap import build_registry
from toxagent.tools.registry import ToolContext
from toxagent.application.investigation.knowledge_service import KnowledgeBase
from toxagent.knowledge import retrieve, Purpose
from evals.search.run import load_gold

async def strict_storage():
    column_lengths.install()
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.create_schema()
    try:
        s,r,_ = await rig(db)
        kb = KnowledgeBase.packaged()
        reg = build_registry(db,None,None,research_provider=FullTextStubProvider(),knowledge_base=kb)
        ctx = ToolContext(s.id,r.id,ACTOR,"decision_support",datetime.now(timezone.utc)+timedelta(minutes=5))
        t = reg.get("search_knowledge")
        query = next(q["query"] for q in load_gold() if q["id"] == "s02")
        print([(h.passage.passage_id, len(h.passage.locator))
               for h in retrieve(kb.packs,Purpose.PRINCIPLE,query).hits])
        try:
            response = await t.handler(ctx,t.input_model(purpose="principle",query=query))
            print("registered",len(response.model_view["results"]))
        except StatementError as err:
            if not isinstance(err.orig, column_lengths.ValueTooLong):
                raise
            print(type(err.orig).__name__,str(err.orig)[:120])
    finally:
        await db.dispose()

asyncio.run(strict_storage())
```

**Quan sát:** Hit thứ ba là `K5:web:ema.europa.eu:73c5d5bb93:01`, locator dài 120 ký tự. Bộ kiểm tra phát `ValueTooLong` ở cột 80 ký tự. Đừng cắt chuỗi xuống 80: hai tiêu đề dài có thể chung tiền tố. Dùng locator máy ổn định, lưu tiêu đề gốc riêng và kiểm tra cả SQL lẫn schema trích dẫn khi build.

## Giao với tập kiểm thử predictor

Chạy lệnh ở `backend/control`. Đây chỉ là giao theo đúng chuỗi canonical đã lưu, không ghép parent, không so nhãn và không đọc dữ liệu huấn luyện.

```bash
jq -n --slurpfile pack src/toxagent/knowledge/packs/K1R/passages.jsonl \
  --slurpfile split ../predictor/evals/benchmark/manifests/eval-split-v1.json '
  ($pack | map(.about_subject | sub("^smiles:";"")) | unique) as $subjects |
  $split[0].datasets | to_entries | map(
    [.value.test[].canonical_smiles] as $test |
    {dataset:.key, test:($test|length), subjects:($subjects|length),
     match:([$subjects[] | select(. as $s | $test | index($s))]|length)})'
```

**Quan sát:** Trong 31 khóa K1R, có 7 khóa gặp ở 2.690 dòng test hERG và 4 khóa gặp ở 783 dòng test Tox21. Không cộng hai con số thành 11 mẫu riêng. Trùng cấu trúc không chứng minh trùng thí nghiệm, lộ nhãn hay lỗi train/test. K1R chứa hERG, không phải nhãn Tox21. Phải kiểm tra thêm nguồn gốc hoạt tính, họ dữ liệu và ngày phát hành trước khi gọi đây là kiểm định độc lập.

## Kiểm thử hồi quy đã chạy

Chạy từ `backend/control` với SQLite tạm của fixture; không cài thêm dependency. Đợt đầu 274 đạt, một ca `test_a_label_sentence_about_qt_is_context_and_never_a_verdict` lỗi `sqlite3.OperationalError: database is locked`. Chạy lại riêng ca đó đạt; lần chạy lại toàn bộ nhóm dưới đây đạt 275/275. Không cộng các lượt chạy thành số test mới.

```bash
env -u TOXAGENT_TEST_DATABASE_URL -u TOXAGENT_REQUIRE_POSTGRES \
  PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 .venv-test/bin/python -m pytest \
  -q --tb=short -p no:cacheprovider \
  tests/unit/test_knowledge*.py tests/unit/test_theory_brief.py \
  tests/integration/test_knowledge_evidence_relations.py tests/e2e/test_knowledge*.py \
  tests/unit/test_standing.py tests/unit/test_standing_scenario.py \
  tests/e2e/test_standing_through_the_product.py tests/unit/test_research_effort.py \
  tests/e2e/test_adaptive_research.py tests/e2e/test_subjectless_research.py tests/p0
```

Các phép dò trên đi xa hơn test hiện có ở chỗ ghép các thao tác qua gói và kiểm mọi locator. Chúng chưa phải test CI và không đo mức độ chọn đúng công cụ của LLM. Khi triển khai, chuyển từng hành vi mong muốn thành test hồi quy, không đóng băng đầu ra sai của phiên bản này.
