# ToxAgent: Sổ tái lập kiểm chứng agent và output

[Mục lục](../../../plans/agent-layer/README.md) · [Bản kiểm toán](architecture-audit.md) · [Kết quả đối chiếu](#kết-quả-đối-chiếu-tại-thời-điểm-kiểm-toán)

Bản kiểm chứng ngày 29/12/2026 cho code `325bf3a`. Chạy từ gốc repo trong môi trường cục bộ, không cần gọi model, predictor hay kho tài liệu. Các phép đo từ benchmark cần đúng bộ dữ liệu nội bộ, không đi kèm tệp này. Kết quả in số liệu tổng hợp, ví dụ tự soạn và mã ca kiểm thử, không in nội dung hội thoại gốc, định danh phiên, định danh người dùng hoặc cấu trúc của mẫu benchmark.

## Cách chạy

Chạy cả khối dưới đây từ thư mục gốc của repo. Hai lệnh trích khối lệnh vào stdin, không tạo file code trong ứng dụng. Đã kiểm tra với Python 3.12.3 của test suite, Node 22.23.2 và thư viện frontend hiện có. Nếu clone thiếu bộ benchmark nội bộ thì Python vẫn kiểm tra routing và ngân sách schema, còn JavaScript chạy ví dụ tổng hợp. Không chạy từng khối Python rời vì chúng dùng chung biến theo thứ tự trong tài liệu.

```bash
N=docs/internal/audit/agent-layer-2026-12-29/evidence-notebook.md
awk '/^\x60\x60\x60python$/{on=1;next}/^\x60\x60\x60$/{on=0}on' "$N" | env -i HOME="$HOME" PATH="$PATH" LANG=C.UTF-8 PYTHONPATH=backend/control/src:backend/control backend/control/.venv-test/bin/python -B -
awk '/^\x60\x60\x60javascript$/{on=1;next}/^\x60\x60\x60$/{on=0}on' "$N" | node --experimental-strip-types --input-type=module
```

## Kiểm tra router và prompt

Đây là một bộ tình huống chẩn đoán có chủ đích, không lấy mẫu từ người dùng và không phải ước lượng accuracy hay thiên lệch ngôn ngữ. Cả 40 câu đều giả định có đúng một analysis được chọn, đã có kết quả cần đọc, có đủ quyền truy xuất, không có tiền đề mới. Tiêu chí định trước: L chỉ đọc dữ kiện đã có, I cần đối chiếu bên ngoài hoặc nhận định. Phép dò bổ sung có nhãn X không vào mẫu số. Đo kích thước bằng bộ ước tính của chính repo trên mô tả tool, không phải tokenizer hay hóa đơn của nhà cung cấp.

```python
import json, math, sqlite3, statistics as st, sys
from toxagent.application.investigation.scientific_case_service import report_dossier_view
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock
from toxagent.application.conversation.router import RouteRequest, route
from toxagent.application.investigation import router, goal_contract as gc
from toxagent.harness.prompt_budget import estimate_tokens, render_tool_schemas
from toxagent.platform.config import IndependentEvidenceSettings
from toxagent.research.interfaces import FullTextCapableProvider
from toxagent.tools.bootstrap import build_registry
from toxagent.domain.observation import Observation, ObservationKind, Producer
from toxagent.domain.ids import SESSION, RUN, new_id
from toxagent.validation.fallback import build_fallback_answer
from tests.support.predictor import prediction as stub_prediction
for endpoints in (("herg",),("tox21",),("clintox",),("herg","tox21","clintox")):
    sid,rid,now=new_id(SESSION),new_id(RUN),datetime.now(timezone.utc)
    obs=Observation.create(session_id=sid,run_id=rid,producer=Producer.PREDICTOR,
        kind=ObservationKind.PREDICTION,schema_version="toxpred-prediction-v1",
        canonical_payload=stub_prediction(endpoints=endpoints),
        model_projection={},provenance={},now=now)
    fallback=build_fallback_answer(session_id=sid,run_id=rid,observations=[obs],language="vi",now=now)
    print("FIXTURE",endpoints,"fields", [c.field_path for c in fallback.claims],
          "inline", [c.field_path for c in fallback.claims if c.rendered_value in fallback.answer_markdown])

probes = {
"L.vi": [
    "Xác suất hERG là bao nhiêu?", "Cho mình xem điểm hERG.",
    "Cho tôi biết nhãn ClinTox.", "Ngưỡng Tox21 NR-AR đang là bao nhiêu?",
    "Điểm hERG?", "Kết quả hERG đâu rồi?",
    "Đọc lại nhãn hERG giúp tôi.", "Xem lại kết quả Tox21 đã lưu.",
    "Trả về score và threshold hERG của lần chạy này.",
    "Chỉ đọc xác suất hERG, không tìm thêm bằng chứng."
],
"L.en": [
    "What is the hERG score?", "Show me the ClinTox label.",
    "Give me the decision threshold for hERG.", "Which stage failed?",
    "hERG score?", "Repeat the hERG prediction.",
    "Print the stored Tox21 results.", "Return only the saved hERG label.",
    "What did the model predict for hERG?",
    "Show the hERG value from the snapshot, no literature search."
],
"I.vi": [
    "Có bằng chứng nào về kết quả hERG không?", "Tại sao mô hình dự đoán hERG như vậy?",
    "Nghiên cứu nói gì về hERG?", "Xác suất hERG có đáng tin không?",
    "Giá trị hERG trên ChEMBL là bao nhiêu?", "Cho tôi xem hồ sơ trên PubChem.",
    "Cho mình xem trích dẫn từ Europe PMC.", "Theo các tác giả khác, con số đo được là bao nhiêu?",
    "So sánh kết quả hERG với bằng chứng đã công bố.",
    "Đối chiếu hERG với dữ liệu thực nghiệm độc lập."
],
"I.en": [
    "What does the literature say about hERG?", "Is this hERG prediction reliable?",
    "Is there evidence contradicting the Tox21 result?", "Why is this score low?",
    "What is the measured hERG value in ChEMBL?", "Show me published results for hERG.",
    "What does PubChem say about this compound?", "Show me the citations from Europe PMC.",
    "Compare the prediction with the measured hERG evidence.",
    "Check this model output against independent measurements."
]}
for group, questions in probes.items():
    target = router.READ_EXPLAIN if group.startswith("L") else router.INVESTIGATE
    tab = Counter()
    for n, question in enumerate(questions, 1):
        intent = route(RouteRequest(text=question, has_active_analysis=True))
        decision = router.classify(question=question, has_subject=True,
                                   artifact_refs=["analysis:example"], candidate_count=1)
        actual = decision.route if intent.intent.value == "decision_support" else intent.intent.value
        tab[actual] += 1
        if actual != target:
            print("DIFF", group, n, actual, decision.reason_codes, question)
    print("ROUTES", group, tab[target], "/", len(questions), dict(tab))
for question, bound, n in [
    ("Tôi có nên tin kết quả hERG không?", True, 1),
    ("What is the difference between the hERG threshold and the score?", True, 1),
    ("So sánh điểm và ngưỡng hERG.", True, 2),
    ("How is the hERG model evaluated?", False, 0),
    ("Bằng chứng về hERG là gì?", False, 0),
    ("hERG là gì?", False, 0),
    ("Giải thích ý nghĩa điểm hERG, chỉ dùng dữ liệu có sẵn.", True, 1),
    ("Tôi muốn biết biên an toàn của hERG.", True, 1),
    ("What is the hERG margin?", True, 1),
    ("Dự đoán SR-p53 cho tôi.", True, 1),
    ("Show the results for Tox21 NR-AR and hERG.", True, 1),
]:
    step = route(RouteRequest(text=question, has_active_analysis=bound))
    decision = router.classify(question=question, has_subject=bound, candidate_count=n,
                               artifact_refs=["analysis:example"] if bound else [])
    endpoint = gc.endpoint_named(question)
    needs, gap = gc.requirements(question, has_measurement=False, has_exposure=False)
    standing = bool(gc.standing_question(route=decision.route, endpoint=endpoint, actions=[gc.STANDING_TOOL]))
    if step.intent.value != "decision_support":
        print("X", question, step.intent.value, "no serving route")
    else:
        print("X", question, decision.route, decision.reason_codes, endpoint, needs, gap, "standing?", standing)
provider = Mock(spec=FullTextCapableProvider)
registry = build_registry(None, None, None, research_provider=provider, compound_provider=provider,
    pubchem_assay_provider=provider, independent_evidence=(provider, provider, provider, IndependentEvidenceSettings()))
def weight(desc):
    return estimate_tokens(render_tool_schemas(desc))
for profile in ["decision_support", "decision_support_read", "decision_support_repair", "claim_review", "report_synthesis"]:
    descriptors = registry.descriptors(profile)
    print("REG", profile, len(descriptors), weight(descriptors), sorted(
        [(weight([d]),d["name"]) for d in descriptors], reverse=True)[:6])
```

## Đọc lại Study 2 và Study 4

Chỉ đọc records hợp lệ. Kiểm tra khóa (arm, case, trial); đối chiếu các dòng sản phẩm với run_id trong các SQLite dựa trên chính ID của run, không dựa vào thứ tự file hay trial. Chỉ tính thống kê có dữ liệu. P95 dùng quan sát thứ ceil(0,95 n). Đơn vị của Study 4 là câu trả lời trên từng case trong một nhánh. Đây không phải một thử nghiệm mới, không dùng số liệu này để khẳng định hiệu quả trên sản xuất.

```python
base = Path(".data/benchmarks/ladder-2026-12-25-round2")
if not (base/"study4"/"records.jsonl").exists():
    print("Không có dữ liệu benchmark nội bộ. Dừng sau phép dò code.")
    sys.exit(0)
def one_count(items):
    return dict(Counter(items).most_common())
def qs(xs):
    xs = sorted(v for v in xs if v is not None)
    if not xs: return None
    return (round(st.median(xs), 2), round(xs[math.ceil(.95*len(xs))-1], 2))
def groupby(xs, key):
    table = defaultdict(list)
    for x in xs: table[key(x)].append(x)
    return table
def result(r):
    if r["status"]!="completed" and r["arm"]!="Q_bare": return r["status"]
    if r["shown"]["is_fallback"]: return "fallback"
    if r["shown"]["disposition"] != "publish": return "facts_only"
    return r["shown"].get("review_status") or "bare"
def tools(r):
    return [t["tool_name"] for t in r.get("tools", [])]
def stats(rows):
    print("TIME, MODEL, TOOL, SHOWN_WORDS p50,p95",
        qs(r["seconds"] for r in rows), qs(r.get("model_calls") for r in rows),
        qs(r.get("tool_calls") for r in rows), qs(len(r["shown"]["text"].split()) for r in rows))
    print("RELEASE",one_count(result(r) for r in rows),
          "STOP",one_count(r.get("stop_reason") for r in rows))
for number in (2,4):
    folder = base/f"study{number}"
    data = [json.loads(s) for s in (folder/"records.jsonl").read_text().splitlines() if s.strip()]
    assert len(data)==len({(r["arm"],r["case_id"],r["trial"]) for r in data})
    if number==4:
        gold = {r["case_id"]:r for r in json.loads((folder/"sample.json").read_text())}
    for arm,rows in sorted(groupby(data,lambda r:r["arm"]).items()):
        print("STUDY",number,arm,len(rows),one_count(r["status"] for r in rows))
        stats(rows)
        if number==4:
            assert len(rows)==len(gold)==len(set(r["case_id"] for r in rows))==60
            def outcome(r):
                if r["call"] not in ("blocker","non_blocker"): return result(r) if r["call"]=="withheld" else r["call"]
                wrong = gold[r["case_id"]]["predictor_wrong"]
                truth = "blocker" if gold[r["case_id"]]["dataset_label"] else "non_blocker"
                return ("fixed" if wrong else "kept") if r["call"]==truth else ("echo" if wrong else "broke")
            print("OUTCOME", one_count(outcome(r) for r in rows))
            if arm=="D_on":
                print("CROSS",one_count(((r.get("ladder") or {}).get("verdict"),outcome(r)) for r in rows))
        if arm=="Q_bare": continue
        print("TOOL REACH",one_count(t for r in rows for t in set(tools(r))))
        print("STOP × DISPOSITION",one_count((r.get("stop_reason"),result(r)) for r in rows))
        print("AT LEAST ONE REJECT",sum(any(d["outcome"]=="rejected" for d in r.get("drafts",[])) for r in rows))
        print("ERROR PER RUN",one_count(v for r in rows for v in {v for d in r.get("drafts",[]) for v in d.get("violations",[])}))
        if number==4 and arm=="D_on":
            for bucket,subset in groupby(rows,result).items():
                print("BUCKET",bucket,len(subset));stats(subset)
                print("VIOLATIONS",one_count(v for r in subset for v in {v for d in r.get("drafts",[]) for v in d.get("violations",[])}))
            print("N STANDING CALLS",one_count(tools(r).count("assess_prediction_standing") for r in rows))
            print("STANDING TOOL DURATION (sec, sum within each run)", qs(
                sum(t["duration_ms"] for t in r["tools"] if t["tool_name"]=="assess_prediction_standing")/1000 for r in rows))
            print("PLAN FIRST",one_count(tools(r)[0] for r in rows))
            seen=[{t["tool_name"] for t in r["tools"] if t["phase"] in ("investigator","hard_correction")} for r in rows]
            print("INVESTIGATOR DISTINCT p50,p95",qs(map(len,seen)),"union",len(set().union(*seen)))
            print("PHASE reach",one_count(ph for r in rows for ph in {t["phase"] for t in r["tools"]}))
            print("DRAFT #1",one_count(r["drafts"][0]["outcome"] if r["drafts"] else "none" for r in rows))
            print("STOP × call",one_count((r.get("stop_reason"),r["call"]) for r in rows))
```

## Bản ghi, phiên bản bằng chứng và fallback

Phần này sử dụng chính bộ tạo fallback và bộ chọn hình của phiên bản đang kiểm tra. Không gọi lại nhà cung cấp. Mô phỏng chọn observation theo analysis đã gắn, không chạy lại scheduler, API hay toàn bộ agent. Đối với nhiều lần kiểm tra, khác ID chưa chứng minh khác kết luận. Phân biệt thay đổi verdict/mode với thay đổi chi tiết của các tầng, và với phiên bản thay đổi mà nội dung vẫn giống nhau.

```python
from toxagent.persistence.sql.mapping import row_to_observation
from toxagent.report.answer_visuals import standing_observation, compose_summary, STANDING_SCHEMA
from toxagent.validation.fallback import build_fallback_answer
def read_db(path):
    con = sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    con.row_factory = sqlite3.Row
    return con
def unpack(r):
    d = dict(r)
    for col in ("canonical_payload","model_projection","required_limitations","provenance"):
        d[col] = json.loads(d[col])
    d["created_at"] = datetime.fromisoformat(d["created_at"])
    return row_to_observation(d)
for number in (2,4):
    folder = base/f"study{number}"
    rows = [json.loads(s) for s in (folder/"records.jsonl").read_text().splitlines() if s.strip()]
    for arm in ["D_on","D_off"]:
        kept = {r["run_id"]:r for r in rows if r["arm"]==arm}
        db_used,slots = set(),defaultdict(list)
        tally,paths = Counter(),Counter()
        configs, models = Counter(),Counter()
        for f in sorted(folder.glob(f"{arm}-trial*.db")):
            db = read_db(f)
            for rr in db.execute("SELECT * FROM run_results"):
                run = rr["run_id"]
                if run not in kept: continue
                assert run not in db_used
                db_used.add(run)
                r = kept[run]
                detail=json.loads(rr["detail"])
                state=json.loads(db.execute("select state from decision_support_states where run_id=?", (run,)).fetchone()[0])
                tally["policy "+rr["release_policy"]]+=1
                config=state.get("goal_contract",{}).get("budget") or {}
                configs[tuple(config.get(k) for k in ("deadline_s","turn_deadline_s","requested_step_cap",
                    "max_tool_calls","max_searches","max_evidence_reads","max_full_text_reads",
                    "call_accounting","preset"))]+=1
                for b in db.execute("select runtime_manifest from runtime_bindings where session_id=?", (rr["session_id"],)):
                    m=json.loads(b[0])
                    if m.get("parent_run_id")!=run: continue
                    cost=m["prompt_budget"]
                    if m["phase"]=="investigator": models[cost.get("model_id")]+=1
                    slots[m["phase"]].append(cost)
                loaded=state.get("skills",{}).get("loaded",[])
                tally["run w loaded skills"]+=bool(loaded)
                tally["run w offered skills"]+=bool(state.get("skills",{}).get("offered"))
                check=state.get("decision_loop") or {}
                tally["run w actions"]+=bool(check.get("actions"))
                tally["run w hypotheses"]+=bool(check.get("explanations"))
                tally["run w counter_evidence ledger"]+=bool(check.get("counter_evidence"))
                tally["q1 needs empty"]+=not (state.get("goal_contract",{}).get("must_answer") or [{}])[0].get("needs")
                tally["declared_stop"]+=bool(state.get("declared_stop"))
                tally["run w repair attempt(s)"]+=bool(detail.get("repair"))
                for review in detail.get("reviews",[]):
                    paths.update((c["claim_type"],c["path"]) for c in review.get("claim_checks",[]))
                if number!=4 or arm!="D_on": continue
                if result(r)=="facts_only":
                    facts=detail.get("confirmed_facts") or []
                    blocked=set(detail.get("unresolved_claim_ids") or [])
                    fact_pairs={(x["text"],str(x["value"])) for x in facts}
                    overlap=[c for c in db.execute("select * from claims where answer_id=?",(rr["candidate_answer_id"],))
                        if c["id"] in blocked and (c["text"],str(c["rendered_value"])) in fact_pairs]
                    tally["blocked overlaps confirmed TEXT+VALUE runs"]+=bool(overlap)
                    tally["blocked overlaps confirmed TEXT+VALUE claims"]+=len(overlap)
                    tally["facts relation"]+=len(facts)
                    tally["fact text already has value (literal)"]+=sum(str(x["value"]) in x["text"] for x in facts)
                check_rows = list(db.execute("select * from observations where run_id=? and schema_version=? order by created_at", (run,STANDING_SCHEMA)))
                if not check_rows: continue
                checks=[unpack(x) for x in check_rows]
                tally["with standing"]+=1
                if len(checks)>1:
                    tally["more than one observation"]+=1
                    a,z = checks[0].canonical_payload,checks[-1].canonical_payload
                    for field in ("verdict","mode","rungs","readings","lookups","evidence_ids"):
                        tally["first!=last "+field]+=a.get(field)!=z.get(field)
                if result(r)!="fallback": continue
                ordered=[unpack(x) for x in db.execute("select * from observations where analysis_id=? order by created_at", (check_rows[0]["analysis_id"],))]
                new=build_fallback_answer(session_id=rr["session_id"],run_id=run,observations=ordered,
                    language="vi",now=datetime.now(timezone.utc))
                ref=standing_observation(checks, new.cited_observation_ids)
                tally["fallback rebuilt"]+=1
                tally["fallback has standing verdict"]+=any(c.field_path=="verdict" for c in new.claims)
                tally["fallback old markdown has verdict code"]+=checks[0].canonical_payload["verdict"] in r["shown"]["text"]
                tally["fallback with repeated standing"]+=len(checks)>1
                tally["fallback cites non-last"]+=ref is not None and ref.id!=checks[-1].id
                if ref is not None:
                    summary=compose_summary(ref.canonical_payload,ref.id,"vi")
                    tally["fallback summary differs in verdict"]+=summary.verdict!=checks[-1].canonical_payload["verdict"]
                    tally["fallback rungs differ"]+=ref.canonical_payload.get("rungs")!=checks[-1].canonical_payload.get("rungs")
                tally["fallback markdown has numeric claim value"]+=any(c.rendered_value in new.answer_markdown for c in new.claims if c.kind.value=="numeric")
                tally["fallback numeric claims"]+=sum(c.kind.value=="numeric" for c in new.claims)
            db.close()
        print("DATABASE",number,arm,len(db_used),"/",len(kept),dict(tally))
        print("BUDGET",number,arm,"run_s,turn_s,steps,tools,search,read,fulltext,counting,preset",
              dict(configs),"investigator",dict(models))
        print("VERIFICATION PATHS, rounds incl. re-reviews", paths)
        for phase,cs in sorted(slots.items()):
            print("PROMPT",phase,len(cs),qs(c["total_tokens"] for c in cs),
                "median schema fraction",round(st.median(
                    next(x["tokens"] for x in c["components"] if x["component"]=="tool_schemas")/c["total_tokens"] for c in cs),4),
                "unique prefix hashes",len({c["prefix_sha256"] for c in cs}),
                "median cacheable estimate",st.median(c["cacheable_fraction"] for c in cs))
```

## Thí nghiệm nén prompt đối chiếu và kiểm tra phần công bố

Tái dựng từng gói review bằng code hiện hành, đúng candidate và SQLite theo run. Compact chỉ thay block `standing` trùng nội dung bằng tham chiếu cục bộ trong chính gói đó, không loại passage, claim hoặc phạm vi nào. Phép thử khôi phục phải cho bản JSON bằng bản gốc. Đây là phép đo kích thước ngoại tuyến, không phải chứng minh reviewer đọc tham chiếu đúng, giá giảm, cache tốt hơn hoặc latency giảm.

```python
import asyncio, copy
from sqlalchemy.ext.asyncio import create_async_engine
from toxagent.persistence.sql.database import SqlUnitOfWork
from toxagent.application.investigation import claim_review as cr
from toxagent.harness.prompt_budget import measure, split_system_prompt
from toxagent.harness.gateway.release import confirmed_facts
from toxagent.harness.gateway.completion import incomplete_result_text
from toxagent.domain.scientific_case import ScientificCaseV1
from types import SimpleNamespace
def dump(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,default=str)
def table_encode(bundle):
    compact=copy.deepcopy(bundle)
    intern={}
    for c in compact["claims"]:
        for src in c["sources"]:
            if "standing" not in src: continue
            obj=src.pop("standing")
            k=intern.setdefault(dump(obj),"s"+str(len(intern)+1))
            src["standing_ref"]=k
    if intern: compact["standing_by_ref"]={v:json.loads(k) for k,v in intern.items()}
    return compact
def expand(compact):
    y=copy.deepcopy(compact)
    by_ref=y.pop("standing_by_ref",{})
    for c in y["claims"]:
        for src in c["sources"]:
            if "standing_ref" in src: src["standing"]=by_ref[src.pop("standing_ref")]
    return y
def budget(bundle):
    intro=cr.REVIEW_INSTRUCTIONS
    if "standing_by_ref" in bundle:
        intro+=" Resolve each source's standing_ref against standing_by_ref in this bundle."
    fence=chr(96)*3
    prompt=intro+"\n\nThe claims under review, each with the sources it cites:\n"+fence+"json\n"+dump(bundle)+"\n"+fence
    policy,pins,history=split_system_prompt(prompt)
    return measure(profile="claim_review",policy_prefix=policy,tool_schemas=registry.descriptors("claim_review"),
        pinned_facts=pins, history=history,user_message="Review the claims listed in your instructions.")
async def audit_reviews():
    folder=base/"study4"
    kept={r["run_id"]:r for r in map(json.loads,(folder/"records.jsonl").read_text().splitlines()) if r["arm"]=="D_on"}
    rounds,changed=defaultdict(list),Counter()
    for f in sorted(folder.glob("D_on-trial*.db")):
        db=read_db(f)
        engine=create_async_engine("sqlite+aiosqlite:///"+f.resolve().as_uri()+"?mode=ro&immutable=1&uri=true")
        async with engine.connect() as conn:
            await conn.exec_driver_sql("PRAGMA query_only=ON")
            uow=SqlUnitOfWork(conn)
            for rr in db.execute("select * from run_results"):
                run=rr["run_id"]
                if run not in kept: continue
                record=kept[run]
                session=rr["session_id"]
                detail=json.loads(rr["detail"])
                if rr["disposition"]=="partial_facts":
                    dossier=json.loads(db.execute('select dossier from scientific_case_dossiers where run_id=?',(run,)).fetchone()[0])
                    saved=json.loads(db.execute("select state from scientific_cases where id=? and session_id=?",
                        (dossier["case_id"],session)).fetchone()[0])
                    as_read=ScientificCaseV1.from_dict(saved).to_dict()
                    changed["board: identical conclusion after case roundtrip"]+=int(as_read["conclusion"]==saved["conclusion"])
                    changed["board: proposed with content"]+=int(as_read["conclusion"].get("status")=="proposed"
                                                              and bool(as_read["conclusion"]["can_say"]))
                    changed['proposals with can_say in partial_facts']+=int(dossier['conclusion'].get('status')=='proposed' and bool(dossier['conclusion']['can_say']))
                    changed['partial_facts with can_say in report view']+=int(bool(report_dossier_view(dossier)['conclusion']['can_say']))
                manifests=[json.loads(m[0]) for m in db.execute(
                    "select runtime_manifest from runtime_bindings where session_id=?", (session,))]
                measured={m["phase"]:m["prompt_budget"] for m in manifests if m["parent_run_id"]==run}
                evaluations=detail.get("reviews",[])
                if len(evaluations)==2:
                    before,after=evaluations
                    blocked=set(before.get("blocking_claim_ids") or [])
                    old={c["local_ref"]:c for c in db.execute("select * from claims where answer_id=?",(before["answer_id"],))}
                    new={c["local_ref"]:c for c in db.execute("select * from claims where answer_id=?",(after["answer_id"],))}
                    unaffected={k for k,c in old.items() if c["id"] not in blocked}
                    removed={k for k in unaffected if k not in new}
                    diffs={k for k in unaffected & set(new) if old[k]["text"]!=new[k]["text"]}
                    changed.update({"repair_runs":1,"initial_blocks":len(blocked),"initial_total":len(old),
                        "unblocked":len(unaffected),"unblocked_removed":len(removed),"unblocked_reworded":len(diffs),
                        "unblocked_touched_runs":int(bool(removed or diffs)),
                        "one_blocked":int(len(blocked)==1),"lost_limitation_runs":int(bool((detail.get("repair") or {}).get("lost_limitation_codes")))})
                if result(record)=="facts_only":
                    candidate=await uow.answers.get(rr["candidate_answer_id"],session_id=session)
                    blocked=set(detail.get("unresolved_claim_ids") or [])
                    facts=confirmed_facts(candidate)
                    output=incomplete_result_text(SimpleNamespace(detail={**detail,"confirmed_facts":facts}))
                    for c in candidate.claims:
                        if c.claim_id in blocked and any(c.text==x["text"] and c.rendered_value==x["value"] for x in facts):
                            print("OVERLAP CURRENT", record["case_id"], c.kind.value, c.field_path,
                                "sentence in projected message?",c.text in output,
                                "in message stored?",bool(db.execute("""select 1 from messages m join message_parts p on m.id=p.message_id
                                where m.session_id=? and m.role='assistant' and instr(json_extract(p.content,'$.text'),?)>0""",(session,c.text)).fetchone()))
                for i,rev in enumerate(evaluations):
                    phase="review_initial" if i==0 else "review_final"
                    if phase not in measured: continue
                    ans=await uow.answers.get(rev["answer_id"],session_id=session)
                    full=await cr.review_bundle(uow,session_id=session,answer=ans)
                    short=table_encode(full)
                    assert dump(expand(short))==dump(full)
                    before=budget(full)
                    changed["all component sizes and fingerprints matched"]+=int(
                        measured[phase]["components"]==before.to_manifest()["components"])
                    rounds[phase].append((measured[phase]["total_tokens"],before.total_tokens,budget(short).total_tokens,len(full["claims"]),
                        sum("standing" in s for c in full["claims"] for s in c["sources"]),len(short.get("standing_by_ref",{}))))
        db.close()
        await engine.dispose()
    print("CLAIM CHURN",dict(changed))
    for phase,rows in list(rounds.items())+[("both",sum(rounds.values(),[]))]:
        recorded,current,short,nclaims,occurrences,unique=zip(*rows)
        print("DEDUP",phase,"n",len(rows),"recorded/current/compact p50,p95",qs(recorded),qs(current),qs(short),
            "estimator exact",sum(a==b for a,b in zip(recorded,current)),
            "claims",sum(nclaims),"standing blocks",sum(occurrences),"unique within packets",sum(unique),
            "total",sum(current),sum(short),"reduction",round(1-sum(short)/sum(current),5),
            "p50 of per-packet reduction",round(st.median(1-b/a for a,b in zip(current,short)),5))
asyncio.run(audit_reviews())
```

## Mốc thời gian và hiệu lực bản trả lời

Mốc đầu và cuối được tính từ timestamp bản ghi standing, so với `runs.started_at` và `runs.ended_at` của cùng run. Chỉ tính các lượt hợp lệ đã lưu. Đây là khoảng trống về thời điểm dữ liệu sẵn sàng trong backend, không phải số giây chắc chắn rút ngắn trên máy người dùng.

```python
folder=base/"study4"
records=[json.loads(line) for line in (folder/"records.jsonl").read_text().splitlines() if line.strip()]
for arm in ("D_on","D_off"):
    chosen={r["run_id"]:r for r in records if r["arm"]==arm}
    values=defaultdict(list)
    run_stats=Counter()
    for f in sorted(folder.glob(arm+"-trial*.db")):
        db=read_db(f)
        for run in db.execute("select * from runs where intent='decision_support'"):
            rid=run["id"]
            if rid not in chosen: continue
            row=chosen[rid]
            start,end=map(datetime.fromisoformat,(run["started_at"],run["ended_at"]))
            checks=db.execute("""select id,created_at,canonical_payload from observations
                where run_id=? and schema_version=? order by created_at""",(rid,STANDING_SCHEMA)).fetchall()
            values["runtime"].append((end-start).total_seconds())
            run_stats["duration over 300s"]+=int((end-start).total_seconds()>300)
            steps=db.execute("""select type,count(*) as n from event_outbox where run_id=? group by type""",(rid,)).fetchall()
            values["all_events"].append(sum(t["n"] for t in steps))
            values["reasoning_events"].append(sum(t["n"] for t in steps if t["type"]=="agent.reasoning"))
            if checks:
                first,last=[datetime.fromisoformat(x["created_at"]) for x in (checks[0],checks[-1])]
                values["first_check"].append((first-start).total_seconds())
                values["last_check"].append((last-start).total_seconds())
                values["after_first"].append((end-first).total_seconds())
                values["after_last"].append((end-last).total_seconds())
                run_stats["over 30s after last"]+=(end-last).total_seconds()>=30
                run_stats["over 60s after last"]+=(end-last).total_seconds()>=60
                data1=json.loads(checks[0]["canonical_payload"])
                unavailable=any(x.get("state")=="unavailable" for x in (data1.get("lookups") or {}).values())
                run_stats[f"unavailable={unavailable} multi={len(checks)>1}"]+=1
                if len(checks)>1:
                    values["gap_between_versions"].append((last-first).total_seconds())
                    run_stats["last_verdict_different"]+=data1["verdict"]!=json.loads(checks[-1]["canonical_payload"])["verdict"]
                if row["shown"]["disposition"]=="publish":
                    aid=db.execute("select public_answer_id from run_results where run_id=?",(rid,)).fetchone()[0]
                    cited={t[0] for t in db.execute("select distinct observation_id from claims where answer_id=?",(aid,))}
                    ref=next((x for x in reversed(checks) if x["id"] in cited),checks[-1])
                    run_stats["published non-last cited"]+=ref["id"]!=checks[-1]["id"]
                    run_stats["published cited verdict differs from last"]+=json.loads(ref["canonical_payload"])["verdict"]!=json.loads(checks[-1]["canonical_payload"])["verdict"]
            if row["shown"]["disposition"]=="publish":
                values["published_words"].append(len(row["shown"]["text"].split()))
            rs=db.execute("select * from run_results where run_id=?",(rid,)).fetchone()
            dec=json.loads(db.execute("select state from decision_support_states where run_id=?",(rid,)).fetchone()[0])
            if arm=="D_on":
                run_stats["typed:"+rs["knowledge_outcome"]]+=1
                if row["call"] in ("blocker","non_blocker"):
                    run_stats["committed:"+rs["knowledge_outcome"]]+=1
                if row["shown"]["disposition"]=="publish":
                    run_stats["published:"+rs["knowledge_outcome"]]+=1
            if dec.get("declared_stop"):
                run_stats["stop_proposed"]+=1
                run_stats['pair:'+str(dec['declared_stop'].get('reason'))+'->'+str(row['stop_reason'])]+=1
                run_stats["declared_vs_derived_different"]+=dec["declared_stop"].get("reason")!=row["stop_reason"]
            totals=db.execute("""select sum(input_tokens),sum(cache_read_tokens),sum(output_tokens),
                sum(total_tokens),sum(reasoning_tokens) from runtime_usage_events where run_id=?""",(rid,)).fetchone()
            for key,v in zip(("input","cache","output","provider_total","reasoning"),totals): values[key].append(v)
            if result(row)=="facts_only":
                msg=db.execute("""select json_extract(p.content,'$.text') from messages m join message_parts p on m.id=p.message_id
                    where m.role='assistant' and m.session_id=? and p.type='text' order by m.sequence desc limit 1""",(run["session_id"],)).fetchone()
                run_stats["facts text differs from stored message"]+=bool(msg and msg[0]!=row["shown"]["text"])
        db.close()
    assert len(values["runtime"])==len(chosen)
    print("TIMELINE",arm,{k:qs(v) for k,v in values.items()},dict(run_stats))
```

## Đoạn nháp có đi qua kênh tiến độ không?

Đối chiếu các sự kiện `tool.started` của tool nộp answer theo thứ tự với `answer_drafts.generation`, tái tạo preview từ nội dung đã lưu bằng chính `_arguments_preview`. Không đồng nhất cuộc gọi tool với draft: có thể có thêm event mà không có draft. Đếm riêng các dòng bằng nhau, có ít nhất 40 ký tự đầu của văn bản sau khi JSON escape, và có số thứ tự đứng trước `answer.rejected` cùng generation. Một prefix dùng chung cho nhiều draft không cho phép khẳng định phần bị bác nằm trong chính prefix. Không in bản nháp, lý do nội bộ hay nội dung sự kiện.

```python
from toxagent.tools.runner import _arguments_preview
by_arm={(r["arm"],r["case_id"]):r for r in records}
for arm in ("D_on","D_off"):
    selected={r["run_id"]:r for r in records if r["arm"]==arm}
    counters, by_status, by_check, by_gold = Counter(),Counter(),Counter(),Counter()
    for f in sorted(folder.glob(arm+"-trial*.db")):
        db=read_db(f)
        for rr in db.execute("SELECT * FROM run_results"):
            rid=rr["run_id"]
            if rid not in selected: continue
            row=selected[rid]
            counters["n"]+=1
            counters["sessions with more than one result"]+=int(db.execute(
                "select count(*) from run_results where session_id=?",(rr["session_id"],)).fetchone()[0]>1)
            drafts=list(db.execute("select * from answer_drafts where run_id=? order by generation",(rid,)))
            events=[(e[0],json.loads(e[1])) for e in db.execute(
                "select sequence,payload from event_outbox where type='tool.started' and run_id=? order by sequence",(rid,))]
            previews=[(seq,x.get("arguments_preview") or "") for seq,x in events
                      if x.get("tool_name")=="submit_grounded_answer"]
            rejections={json.loads(e[1]).get("candidate_generation"):e[0] for e in db.execute(
                "select sequence,payload from event_outbox where type='answer.rejected' and run_id=?",(rid,))}
            counters["drafts"]+=len(drafts)
            counters["start previews"]+=len(previews)
            counters["rejected drafts"]+=sum(d["outcome"]=="rejected" for d in drafts)
            counters["runs with unequal counts"]+=len(previews)!=len(drafts)
            n_rejected_matches=0
            for (seq,preview),d in zip(previews,drafts):
                obj=json.loads(d["payload"])
                body=obj.get("answer_markdown") or ""
                prefix=json.dumps(body[:40],ensure_ascii=False)[1:-1]
                same=bool(len(body)>=40 and prefix in preview and "answer_markdown" in preview
                          and preview==_arguments_preview(obj))
                counters["draft previews matched"]+=same
                if d["outcome"]!="rejected": continue
                counters["rejected matched"]+=same
                if same and seq<rejections.get(d["generation"],-1):
                    n_rejected_matches+=1
                    counters["matched before rejection"]+=1
            counters["runs with match before rejection"]+=int(n_rejected_matches>0)
            counters["non-published runs with match before rejection"]+=int(
                n_rejected_matches>0 and rr["disposition"]!="publish")
            if arm!="D_on": continue
            case=row["case_id"]
            verdict=row["ladder"]["verdict"]
            truth="blocker" if gold[case]["dataset_label"] else "non_blocker"
            by_gold[verdict,"originally wrong" if gold[case]["predictor_wrong"] else "originally right"]+=1
            if row["call"] in ("blocker","non_blocker"):
                by_status[rr["knowledge_outcome"],"hit" if row["call"]==truth else "miss"]+=1
            for other in ("D_on","D_off","Q_bare"):
                call=by_arm[other,case]["call"]
                by_check[verdict,other,"hit" if call==truth else "miss" if call in ("blocker","non_blocker") else "skip"]+=1
        db.close()
    assert counters["n"]==len(selected)
    print("DRAFT PREVIEW",arm,dict(counters))
    if arm=="D_on":
        print("BY FINAL STANDING",dict(by_gold),dict(by_check))
        print("COMMIT BY KNOWLEDGE",dict(by_status))
```

Bảng `BY FINAL STANDING` dùng nhóm theo standing cuối cùng của D_on cho cả ba nhánh, không giả định D_off và Q_bare đã nhìn thấy nó. `COMMIT BY KNOWLEDGE` chỉ xét ca D_on có nhãn nhị phân. Đây là lát cắt hậu nghiệm để chẩn đoán, không phải policy mới đã được kiểm định.

## Kiểm tra cách gắn nguồn và cách trình bày tiến độ

Chạy chính `linkifyClaims` và `numberEvidenceMarkers` trên 4 ví dụ tổng hợp và các bản narrative đã công bố của Study 4. So khớp markdown của draft đã điền placeholder với bản server lưu, bỏ qua nếu khác. Đối chiếu `local_ref` của từng vị trí có cả placeholder và marker, sau đó render `AnswerRenderer` bằng React SSR, kiểm tra chỉ số claim trên chip đã thành `<sup>` trong HTML. Mỗi claim chỉ được gắn một lần. Không dùng số chip để ước lượng số nhận định đúng; thiếu chip không đồng nghĩa thiếu căn cứ. Đây không phải kiểm thử pixel, thao tác người dùng hay môi trường production. Chỉ chạy trên checkout đáng tin cậy, với thư viện frontend của dự án đã cài.

Phép dò bổ sung đưa từng sự kiện nộp answer qua reducer rồi dựng `RunTrace` khi đang chạy. Phép dò hồ sơ nạp dữ liệu từ scientific case hoặc dossier tương ứng vào React Query rồi dựng `InvestigationBoard` và `DossierBlock`. Đối với chat, điều kiện có `answer_ref` và `dossier_ref` được kiểm tra trong message; các phiên Study 4 được đối chiếu chỉ có một run result mỗi phiên. Không thực hiện request mạng hoặc nhấp liên kết thật.

```javascript
import { linkifyClaims, numberEvidenceMarkers } from './frontend/src/features/workbench/lib/answerMarkdown.ts';
import { DatabaseSync } from 'node:sqlite';
import { readFileSync, existsSync, readdirSync } from 'node:fs';
// Chỉ bundle component frontend local, trong bộ nhớ, không khởi động browser hoặc web server.
// Không đưa dữ liệu hay chuỗi của benchmark vào mã biên dịch.
import {createRequire} from 'node:module';
process.env.NODE_ENV='production';
const req=createRequire(process.cwd()+'/frontend/package.json');
const result=req('esbuild').buildSync({
  entryPoints:['frontend/src/features/workbench/answer/AnswerRenderer.tsx'],write:false,
  bundle:true,jsx:'automatic',platform:'node',format:'cjs',
  external:['react','react/*','react-dom','react-router','@tanstack/react-query','lucide-react','@radix-ui/*'],
  define:{'import.meta.env':'{}'},logLevel:'silent'
});
const moduleUnderTest={exports:{}};
new Function('require','module','exports',result.outputFiles[0].text)(req,moduleUnderTest,moduleUnderTest.exports);
const {AnswerRenderer}=moduleUnderTest.exports;
const {createElement:h}=req('react'),{renderToStaticMarkup:ssr}=req('react-dom/server');
const {MemoryRouter}=req('react-router'),{QueryClientProvider,QueryClient}=req('@tanstack/react-query');
function renderedClaimIndices(md,claims){
  const answer={answer_id:'audit',answer_markdown:md,claims,limitations:[],recommended_next_steps:[],is_fallback:false};
  const html=ssr(h(QueryClientProvider,{client:new QueryClient()},h(MemoryRouter,null,
       h(AnswerRenderer,{sessionId:'demo',answer}))));
  return new Set([...html.matchAll(/<sup[^>]*>([0-9]+)<\/sup>/g)].map(m=>Number(m[1])-1));
}
const examples=[
  ['Điểm ở dòng B: 0.25. Điểm ở dòng A: 0.25.', [['A','0.25'],['B','0.25']]],
  ['The finding is indirect.', [['D','direct']]],
  ['Đã có 5 bản ghi.', [['X','5']]],
  ['Kết quả 0,240.', [['X','0.240']]]
];
for (const [txt,pairs] of examples)
  console.log(linkifyClaims(txt,pairs.map(([claim_id,rendered_value])=>({claim_id,rendered_value,citation_ids:[]}))));
const folder='.data/benchmarks/ladder-2026-12-25-round2/study4/';
// Dùng riêng một sự kiện bắt đầu và trạng thái running để thử đường reducer -> RunTrace.
// So text node sau khi loại tag, tránh tính một title/tooltip là nội dung trực tiếp.
const traceBundle=req('esbuild').buildSync({
  stdin:{contents:[
    "export {RunTrace} from './frontend/src/features/workbench/transcript/RunTrace.tsx';",
    "export {InvestigationBoard} from './frontend/src/features/workbench/investigation/InvestigationBoard.tsx';",
    "export {createSessionEventsState,sessionEventsReducer} from './frontend/src/features/workbench/store/sessionEventsReducer.ts';"
  ].join('\n'),resolveDir:process.cwd(),loader:'ts'},
  write:false,bundle:true,jsx:'automatic',platform:'node',format:'cjs',
  external:['react','react/*','react-dom','react-router','@tanstack/react-query','lucide-react','@radix-ui/*'],
  define:{'import.meta.env':'{}'},logLevel:'silent'
});
const traceModule={exports:{}};
new Function('require','module','exports',traceBundle.outputFiles[0].text)(req,traceModule,traceModule.exports);
const {RunTrace,createSessionEventsState,sessionEventsReducer}=traceModule.exports;
const {InvestigationBoard}=traceModule.exports;
const plainText=html=>html.replace(/<[^>]*>/g,'').replace(/&(amp|lt|gt|quot|#x27);/g,(_,token)=>({
  amp:'&',lt:'<',gt:'>',quot:String.fromCharCode(34),'#x27':String.fromCharCode(39)
})[token]);
function previewInTrace(event){
  const seed=createSessionEventsState(event.sequence-1);
  const s=sessionEventsReducer(seed,{type:'event.received',event});
  const run={run_id:event.run_id,created_at:event.occurred_at,started_at:event.occurred_at,status:'running'};
  const rendered=ssr(h(MemoryRouter,null,h(RunTrace,{run,entries:s.liveTrace[event.run_id]??[],
                                                   activities:[],sessionId:'fixture'})));
  return rendered.includes('aria-expanded="true"') && plainText(rendered).includes(event.payload.arguments_preview);
}
function boardShowsProposal(c){
  if(c.conclusion.status!=='proposed'||!c.conclusion.can_say.length)return false;
  const client=new QueryClient();
  client.setQueryData(['cases','fixture'],{cases:[{case_id:c.case_id,status:c.status,question:c.question}]});
  client.setQueryData(['case','fixture',c.case_id],c);
  const markup=ssr(h(QueryClientProvider,{client},h(MemoryRouter,null,
        h(InvestigationBoard,{sessionId:'fixture'}))));
  const text=plainText(markup);
  return text.includes('Có thể nói') && c.conclusion.can_say.some(x=>x.text && text.includes(x.text));
}
// Cùng một dossier, kiểm tra nhánh chat có answer_ref và dossier_ref.
const dossierBundle=req('esbuild').buildSync({
  entryPoints:['frontend/src/features/workbench/transcript/DossierBlock.tsx'],write:false,
  bundle:true,jsx:'automatic',platform:'node',format:'cjs',
  external:['react','react/*','react-dom','react-router','@tanstack/react-query','lucide-react','@radix-ui/*'],
  define:{'import.meta.env':'{}'},logLevel:'silent'
});
const dossierModule={exports:{}};
new Function('require','module','exports',dossierBundle.outputFiles[0].text)(req,dossierModule,dossierModule.exports);
function hasProposedCanSay(d){
  const client=new QueryClient();
  client.setQueryData(['dossier','fixture',d.run_id],d);
  const markup=ssr(h(QueryClientProvider,{client},h(dossierModule.exports.DossierBlock,
    {runId:d.run_id,sessionId:'fixture'})));
  const normal=(s)=>s.replace(/&(amp|lt|gt|quot|#x27);/g,(_,token)=>({
    'amp':'&','lt':'<','gt':'>','quot':String.fromCharCode(34),'#x27':String.fromCharCode(39)
  })[token]);
  const visible=normal(markup.replace(/<[^>]*>/g,''));
  return visible.includes('Có thể nói') && d.conclusion.can_say.some(x=>x.text && visible.includes(x.text));
}
// Phụ trợ riêng cho audit: giữ khoảng ký tự khi server điền placeholder, sau đó đối
// chiếu với anchor thật của UI. Bỏ ca không dựng khớp 100%, không đoán từ ý nghĩa.
function markerParity(ans, claims, anchors, counters) {
  const raw=JSON.parse(ans.payload).answer_markdown;
  const byRef=new Map(claims.map(c=>[c.local_ref,c]));
  let md='', from=0; const spans=new Map();
  for (const m of raw.matchAll(/\{\{\s*([a-z][a-z0-9_]{0,31})\s*\}\}/g)){
    const c=byRef.get(m[1]);
    if(!c){counters.unclear++;return;}
    md+=raw.slice(from,m.index);
    const start=md.length;
    md+=c.rendered_value??c.text;
    if(c.rendered_value)spans.set(start,{val:c.rendered_value,claim:c.claim_id,field:c.field_path,obs:c.observation_id});
    from=m.index+m[0].length;
  }
  md+=raw.slice(from);
  if(md!==ans.md){counters.unclear++;return;}
  const norm=numberEvidenceMarkers(md,claims);
  const mapped=new Map(); const tick=String.fromCharCode(96);
  for(const [k,c] of spans){
    const p=numberEvidenceMarkers(md.slice(0,k),claims).length;
    if(norm.slice(p,p+c.val.length)!==c.val){counters.unclear++;return;}
    mapped.set(p,c);
  }
  let pos=0,last=0,matched=0,wrong=0,differentField=0,ssrWrong=0,ssrCompared=0;
  const chips=renderedClaimIndices(ans.md,claims);
  const wrongExamples=[];
  for(const a of anchors){
    pos+=a.index-last;
    const wrapped=norm.startsWith(tick+a[1]+tick,pos);
    const start=pos+(wrapped?1:0);
    if(!norm.startsWith(a[1],start)){counters.unclear++;return;}
    const expected=mapped.get(start);
    if(expected && expected.val===a[1]){
      matched++;
      const shown=chips.has(claims.findIndex(c=>c.claim_id===a[2]));
      ssrCompared+=Number(shown);
      if(expected.claim!==a[2]){
        wrong++;
        const linked=claims.find(c=>c.claim_id===a[2]);
        if(expected.field!==linked.field_path || expected.obs!==linked.observation_id){
          differentField++;
          if(shown){ssrWrong++;wrongExamples.push([expected.field,linked.field_path]);}
        }
      }
    }
    pos+=a[1].length+(wrapped?2:0);
    last=a.index+a[0].length;
  }
  counters.ok++;
  counters.placeholders+=mapped.size;
  counters.matched+=matched;
  counters.wrong+=wrong;
  counters.wrongRuns+=Number(wrong>0);
  counters.differentField+=differentField;
  counters.differentFieldRuns+=Number(differentField>0);
  if(!counters.ssrRuns && ssrWrong)console.log('field pairs (expected, rendered)',wrongExamples.slice(0,2));
  counters.chips+=chips.size;
  counters.ssrCompared+=ssrCompared;
  counters.ssrWrong+=ssrWrong;
  counters.ssrRuns+=Number(ssrWrong>0);
}
if(existsSync(folder+'records.jsonl')){
  const rows=readFileSync(folder+'records.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x));
  for(const arm of ['D_on','D_off']){
    const audit={partial:0,proposed:0,notMounted:0,mounted:0,fallback:0,projected:0};
    const board={renderedProposals:0,withoutAnswerRef:0};
    const traces={payload:0,textNode:0};
    const allRuns=new Set(rows.filter(r=>r.arm===arm).map(r=>r.run_id));
    const valid=new Set(rows.filter(r=>r.arm===arm && r.shown.disposition==='publish' && !r.shown.is_fallback).map(r=>r.run_id));
    const sums={runs:0,all:0,values:0,under2:0,multiValueRuns:0,markers:0,markerRuns:0,substringMarkers:0,substringRuns:0};
    const parity={ok:0,unclear:0,placeholders:0,matched:0,wrong:0,wrongRuns:0,differentField:0,differentFieldRuns:0,chips:0,ssrCompared:0,ssrWrong:0,ssrRuns:0};
    for(const file of readdirSync(folder).filter(x=>x.startsWith(arm+'-trial')&&x.endsWith('.db'))){
      const db=new DatabaseSync(folder+file,{readOnly:true});
      const previewSql="select sequence,event_id,run_id,type,entity_id,occurred_at,payload from event_outbox "+
        "where type='tool.started' and json_extract(payload,'$.tool_name')='submit_grounded_answer' order by sequence";
      for(const e of db.prepare(previewSql).all()){
        if(!allRuns.has(e.run_id))continue;
        e.payload=JSON.parse(e.payload);
        if(!e.payload.arguments_preview?.includes('answer_markdown'))continue;
        traces.payload++;
        traces.textNode+=Number(previewInTrace(e));
      }
      const dossierSql="select r.run_id,d.dossier,c.state,a.is_fallback,(select group_concat(p.type) from messages m "+
        "join message_parts p on m.id=p.message_id where m.session_id=r.session_id and m.role='assistant') parts "+
        "from run_results r join scientific_case_dossiers d on r.run_id=d.run_id "+
        "join scientific_cases c on c.id=d.case_id and c.session_id=r.session_id "+
        "left join answers a on r.public_answer_id=a.id where r.disposition='partial_facts'";
      for(const rr of db.prepare(dossierSql).all()){
        if(!allRuns.has(rr.run_id)) continue;
        audit.partial++;
        const d=JSON.parse(rr.dossier),parts=(rr.parts||'').split(',');
        const boardShown=boardShowsProposal(JSON.parse(rr.state));
        board.renderedProposals+=Number(boardShown);
        board.withoutAnswerRef+=Number(boardShown && !parts.includes('answer_ref'));
        if(d.conclusion.status!=='proposed'||!d.conclusion.can_say.length)continue;
        audit.proposed++;
        if(!parts.includes('answer_ref')||!parts.includes('dossier_ref')){audit.notMounted++;continue;}
        audit.mounted++;
        audit.fallback+=Number(!!rr.is_fallback);
        audit.projected+=Number(hasProposedCanSay(d));
      }
      const sql='select a.id,a.answer_markdown as md,a.run_id,d.payload from answers a join run_results r on a.id=r.public_answer_id join answer_drafts d on d.answer_id=a.id';
      for(const ans of db.prepare(sql).all()){
        if(!valid.has(ans.run_id)) continue;
        const claims=db.prepare('select id as claim_id,kind,rendered_value,text,local_ref,field_path,observation_id from claims where answer_id=? order by position').all(ans.id);
        for(const c of claims)c.citation_ids=db.prepare('select evidence_id from claim_sources where claim_id=?').all(c.claim_id).map(x=>x.evidence_id);
        const vs=claims.map(c=>c.rendered_value).filter(Boolean);
        const eligible=vs.filter(x=>x.length>=2);
        const linked=linkifyClaims(numberEvidenceMarkers(ans.md,claims),claims);
        const anchors=Array.from(linked.matchAll(/\[([^\]\n]+)\]\(claim:([^)]+)\)/g));
        const inside=anchors.filter(a=>{
          const isWord=ch=>!!ch && /[\p{L}\p{N}_]/u.test(ch);
          return (isWord(linked[a.index-1]) && isWord(a[1][0])) ||
            (isWord(linked[a.index+a[0].length]) && isWord(a[1].at(-1)));
        });
        sums.runs++;sums.all+=claims.length;sums.values+=vs.length;sums.under2+=vs.length-eligible.length;
        markerParity(ans,claims,anchors,parity);
        sums.multiValueRuns+=Number(new Set(eligible).size<eligible.length);
        sums.markers+=anchors.length;sums.markerRuns+=Number(anchors.length>0);
        sums.substringMarkers+=inside.length;sums.substringRuns+=Number(inside.length>0);
      }
      db.close();
    }
    if(sums.runs!==valid.size)throw Error('Unmatched DB rows');
    console.log(arm,sums,parity,audit,'TRACE SSR',traces,'BOARD SSR',board);
  }
}
```

## Kết quả đối chiếu tại thời điểm kiểm toán

Đây là kết quả mong đợi khi kiểm toán checkout và dữ liệu đã mô tả, không phải chỉ tiêu phải giữ sau khi sửa lỗi. Tên biến bên trái là chuỗi có thể tìm trong stdout. Node 22 có thể báo `ExperimentalWarning` cho SQLite; đây không phải lỗi so khớp.

| Nhóm | Kết quả cần thấy |
|---|---|
| `FIXTURE` | Chỉ hERG có 2 trường, chỉ Tox21 có 0, chỉ ClinTox có 2. Đây là fixture kiểm logic fallback, không phải danh mục endpoint được phục vụ. |
| `ROUTES` | L.vi 4/10, L.en 5/10; I.vi 5/10, I.en 6/10 theo quy tắc phân nhóm ở đầu sổ. |
| `REG` | Số tool / token schema ước tính: full 24 / 18.136; read 13 / 8.229; repair 4 / 5.793; review 1 / 344. |
| `DATABASE` và `BUDGET` | 24 + 24 + 60 + 60 run sản phẩm khớp; strict-reviewed-v2. Deadline 900 / 700 giây, cách tính action-read-ceiling-v1. |
| `OUTCOME` và `CROSS` | D_on sửa 6, giữ đúng 17, sai 8, 14 fallback, 7 facts-only, 5 cannot_tell, 3 no_call. |
| `BY FINAL STANDING` | Toàn bộ 8 nhãn sai D_on thuộc nhóm undetermined. Đây là mô tả hậu nghiệm, không phải bằng chứng hiệu quả trên đối tượng chưa có phép đo. |
| `OVERLAP CURRENT` | Một ca `h4-038` có cùng text và value, xuất hiện trong message lịch sử và bản chiếu dựng lại. |
| `DRAFT PREVIEW` | D_on 57/57 draft bị bác có preview trước sự kiện từ chối, 43 run. D_off 52/52, 39 run. Không dùng số sự kiện làm số người thực sự nhìn thấy. |
| `TRACE SSR` | Chuỗi preview của 122/122 lượt bắt đầu nộp answer D_on và 108/108 D_off có trong text node khi mô phỏng trạng thái running. |
| `BOARD SSR` và `projected` | 21 hồ sơ D_on có đề xuất đọc như kết luận ở Điều tra; 14 gắn trong chat. Bộ chiếu report không giữ kết luận đó trong 21 ca. Không cộng các kênh thành 35 run. |
| `ssrWrong` / `ssrCompared` / `ssrRuns` | D_on 28 / 482, ảnh hưởng 20/39 narrative. D_off 0 / 153, 0/45. |
| `CLAIM CHURN` | 17 lần sửa, 25 claim bị chặn trong 391 claim, 1/366 claim còn lại đổi text, 0 bị bỏ. Khớp fingerprint từng thành phần ở 63/63 gói. |
| `DEDUP both` | 1.058 khối standing thành 63 trong từng gói. 1.773.708 → 437.540 token ước tính, khôi phục đúng, giảm 75,33% trên tổng reviewer prompt. |
| `TIMELINE` | D_on `after_last`: trung vị 54,41 giây, P95 130,17; 58/60 còn ít nhất 30 giây. Thời gian gốc của benchmark từ `records.seconds` dùng đồng hồ khác. |

### Chạy lại hai bộ kiểm thử của ứng dụng

Các lệnh sau tùy chọn, tách biệt với hai lệnh trích khối ở đầu sổ. Chạy từ gốc checkout có sẵn môi trường test backend và dependencies frontend. Backend dùng thiết lập test tạm; không đặt biến dịch vụ thật. Không chạy Playwright, PostgreSQL hoặc các bài có nhãn live trong đợt kiểm toán này.

```bash
(
  cd backend/control || exit 1
  env -i HOME="$HOME" PATH="$PWD/.venv-test/bin:$PATH" LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 \
    .venv-test/bin/python -B -m pytest -p no:cacheprovider tests -q \
    -m 'not live_predictor and not live_runtime and not live_evidence and not postgres' \
    --tb=short --disable-warnings
)
(
  cd frontend || exit 1
  env -i HOME="$HOME" PATH="$PATH" LANG=C.UTF-8 CI=1 NO_COLOR=1 \
    ./node_modules/.bin/vitest run --no-cache --reporter=dot
)
```

Kết quả kiểm tra: control 3.316 passed, 1 skipped, 5 deselected, 13 warnings; frontend 310 passed ở 53 file. Đây là kết quả trên working tree có một số thay đổi test và eval tồn tại từ trước, không phải cam kết rằng checkout sạch của cùng commit có đúng số test. Phép dò mới trong sổ không nằm trong tổng test của dự án.

### Khi code hoặc dữ liệu thay đổi

Nếu không có cả hai Study và DB gốc thì chỉ dùng phần fixture, routing, registry và ví dụ tổng hợp. Không trộn hai vòng chạy. Khi có DB, kiểm tra số dòng và số ID khớp trước, rồi so phiên bản model, policy, budget, profile, provider và dấu vân tay từng thành phần. Không dùng `immutable=1` với database còn đang ghi; sổ chỉ dành cho bản benchmark đóng băng, không dành cho DB sản xuất.

Khi sửa định dạng answer hoặc cấu trúc trạng thái, giữ bộ đọc cũ làm mốc. So phiên bản mới với cùng nội dung được phép hiển thị, kể cả trường hợp không có liên kết, công bố một phần hoặc thiếu dữ liệu. Không đọc `ssrWrong=0` như “đã sửa” nếu `ssrCompared` cũng về 0. Nếu code mới không còn lưu preview hoặc đổi sang cấu trúc node có ID, cần viết phép đo theo biểu diễn mới trước khi so.
