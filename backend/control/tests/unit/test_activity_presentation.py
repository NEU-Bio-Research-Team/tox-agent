from toxagent.tools.activities import activity_for_tool


def test_activity_label_uses_intent_not_raw_tool_name_alone():
    activity = activity_for_tool("get_analysis_slice", status="started", intent="attribution")
    assert activity["label_key"] == "activity.inspecting_factors"
    assert activity["visibility"] == "user"


def test_activity_falls_back_to_the_safe_generic_mapping():
    activity = activity_for_tool("unknown_tool", status="started", intent="report_qa")
    assert activity["label_key"] == "activity.processing"


def test_the_evidence_ladder_has_its_own_label_the_interface_translates():
    activity = activity_for_tool("assess_prediction_standing", status="started", intent="decision_support")
    assert activity["label_key"] == "activity.checking_independent_evidence"
    assert activity["phase"] == "retrieval" and activity["visibility"] == "user"
