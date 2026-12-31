import type { LimitationCode, RunStatus } from '../api/types';

export const RUN_STATUS_LABEL_VI: Record<RunStatus, string> = {
  queued: 'đang chờ',
  running: 'đang chạy',
  validating: 'đang kiểm định',
  completed: 'hoàn tất',
  failed: 'thất bại',
  cancelled: 'đã huỷ',
};

export const INTENT_LABEL_VI: Record<string, string> = {
  analysis: 'phân tích',
  analysis_batch: 'phân tích hàng loạt',
  // ADR 0010: report_qa/evidence_research/attribution no longer route as
  // distinct destinations — new runs land on decision_support. The three
  // legacy labels stay so a historical run still renders.
  decision_support: 'hỗ trợ quyết định',
  report_qa: 'hỏi báo cáo',
  evidence_research: 'tìm evidence',
  attribution: 'attribution',
  structure_recognition: 'nhận diện cấu trúc',
  clarification_required: 'cần làm rõ',
  out_of_scope: 'ngoài phạm vi',
};

/** Plan section 9.4 — each code a fixed, non-optional sentence. A
 * limitation is content, not a disclaimer to summarize or shorten. Five of
 * them belong to the activity workflow's artifacts, and the last to a value
 * the researcher supplied (#61). */
export const LIMITATION_LABEL_VI: Record<LimitationCode, string> = {
  uncalibrated_probability:
    'Xác suất từ mô hình chưa được hiệu chỉnh (uncalibrated) — không phải nguy cơ lâm sàng đã được định cỡ.',
  applicability_is_rule_based:
    'Applicability được đánh giá bằng luật cố định (element_rules_v1), không phải phát hiện out-of-distribution đã học.',
  attribution_not_causality:
    'Attribution chỉ cho biết trọng số đóng góp của mô hình cho đúng một endpoint/task, không chứng minh quan hệ nhân quả.',
  endpoint_unavailable: 'Một hoặc nhiều endpoint được hỏi hiện không khả dụng cho phân tử này.',
  evidence_scope_limited:
    'Evidence được trích dẫn có phạm vi giới hạn — không phải tổng quan toàn diện của y văn.',
  screening_not_safety_assessment:
    'Đây là kết quả sàng lọc tính toán, không phải đánh giá an toàn hay khuyến nghị lâm sàng.',
  background_not_measurement:
    'Phần này dựa trên tài liệu nền từ gói tri thức đã rà soát: nó giải thích phép thử hay phương pháp có thể và không thể cho thấy điều gì, không phải phép đo của hợp chất này và không làm đổi điểm của mô hình hay kết luận đối chiếu.',
  knowledge_pack_not_approved:
    'Phần này dẫn một gói tri thức mà người phụ trách chưa phê duyệt: đây là bản xem trước để đọc và kiểm tra, chưa phải bằng chứng đã rà soát, và không làm đổi điểm của mô hình hay kết luận đối chiếu.',
  evidence_full_text_not_read:
    'Ít nhất một bài báo được trích dẫn chỉ được đọc phần tóm tắt; các kết quả chỉ có trong thân bài hoặc bảng chưa được kiểm tra.',
  activity_interval_is_marginal_coverage:
    'Khoảng activity bao phủ tỷ lệ đã nêu tính trên nhiều ứng viên, không phải bảo đảm cho riêng ứng viên này.',
  pic50_not_therapeutic_efficacy:
    'pIC50 là ước lượng hoạt lực in vitro trên một target trong một bối cảnh assay, không nói gì về hiệu quả điều trị.',
  activity_model_not_admitted:
    'Mô hình activity tạo ra ước lượng này chưa qua admission, nên chưa được kiểm định để dùng cho quyết định.',
  policy_decision_not_a_measurement:
    'Mức ưu tiên là đầu ra của một quy tắc cố định áp lên ước lượng, không phải một phép đo thứ hai.',
  toxicity_not_run_not_negative:
    'Bước đánh giá độc tính chưa chạy cho ứng viên này — đó là chưa có kết quả, không phải kết quả âm tính.',
  user_supplied_value_not_verified:
    'Con số này do nhà nghiên cứu cung cấp — là đầu vào của phép tính, không phải phép đo do sản phẩm này thực hiện hay xác minh.',
};

export const ERROR_CODE_LABEL_VI: Record<string, string> = {
  invalid_request: 'Yêu cầu không hợp lệ.',
  invalid_smiles: 'SMILES không hợp lệ.',
  not_found: 'Không tìm thấy.',
  session_not_found: 'Không tìm thấy session.',
  analysis_not_found: 'Không tìm thấy phân tích.',
  screening_not_found: 'Không tìm thấy screening này trong session hoặc trong dữ liệu replay.',
  api_route_not_found: 'API không có route này. Frontend và control-plane có thể đang lệch phiên bản.',
  unauthenticated: 'Token xác thực không hợp lệ hoặc đã hết hạn.',
  forbidden: 'Bạn không có quyền thực hiện thao tác này.',
  conflict: 'Trạng thái đã thay đổi, vui lòng tải lại.',
  endpoint_unavailable: 'Endpoint này hiện không khả dụng.',
  explanation_not_supported:
    'Mô hình này không có giải thích theo token (rừng ngẫu nhiên, bộ nhớ đồ thị và mạng SMILESGNN không tạo được). Hãy chọn một mô hình ChemBERTa để xem giải thích.',
  capability_unavailable: 'Bản triển khai này chưa bật tính năng đó.',
  structure_recognition_unavailable: 'Dịch vụ nhận diện cấu trúc hiện không phản hồi.',
  smiles_not_detected: 'Không nhận ra cấu trúc trong ảnh. Thử ảnh rõ hơn hoặc nhập SMILES.',
  predictor_not_ready: 'Predictor chưa sẵn sàng.',
  predictor_protocol_error: 'Predictor trả về phản hồi không hợp lệ.',
  runtime_unavailable: 'Runtime agent hiện không khả dụng.',
  runtime_protocol_error: 'Runtime agent trả về phản hồi không hợp lệ.',
  model_not_supported:
    'Nhà cung cấp không chạy được model đã chọn. Hãy chọn model khác ở ô model của khung chat.',
  ai_credential_rejected:
    'Nhà cung cấp model từ chối khoá của hệ thống. Người vận hành cần kiểm tra khoá hoặc số dư.',
  run_budget_exhausted:
    'Agent dùng hết số bước hoặc token cho phép của một lượt mà chưa có câu trả lời đạt kiểm định. Hãy hỏi hẹp hơn.',
  spend_cap_reached:
    'Đã hết hạn mức hỏi agent trong ngày. Hạn mức mở lại vào ngày mới (giờ UTC); dự đoán vẫn dùng được.',
  tool_denied: 'Tool bị từ chối theo capability profile.',
  tool_timeout: 'Tool call vượt quá thời gian cho phép.',
  provider_rate_limited: 'Nhà cung cấp model đang giới hạn tốc độ.',
  evidence_unavailable: 'Evidence hiện không khả dụng.',
  answer_validation_failed: 'Đáp án không qua được kiểm định.',
  deadline_exceeded: 'Run vượt quá thời hạn cho phép.',
  internal_error: 'Lỗi hệ thống nội bộ.',
};

export function errorMessageVi(code: string, fallback: string): string {
  return ERROR_CODE_LABEL_VI[code] ?? fallback;
}
