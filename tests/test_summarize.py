from cocktail.summarize import DummyLLM, chunk_lines, format_transcript, parse_json, summarize, to_markdown

SEG = [
    {"speaker": "SPEAKER_01", "start_time": 3.2, "end_time": 6.0, "words": "mai mình chốt kế hoạch tập luyện nhé"},
    {"speaker": "SPEAKER_00", "start_time": 7.0, "end_time": 9.0, "words": "ok để tôi gửi lịch"},
    {"speaker": "SPEAKER_00", "start_time": 10.0, "end_time": 10.5, "words": ""},
]


def test_format_and_names():
    assert format_transcript(SEG) == ["[00:03] Người 1: mai mình chốt kế hoạch tập luyện nhé",
                                      "[00:07] Người 2: ok để tôi gửi lịch"]


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('Đây là kết quả:\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert parse_json("không có json") == {}


def test_grounding_flags_invented_item():
    s = summarize(SEG, DummyLLM())
    assert s["y_chinh"][0]["co_can_cu"] is True
    assert [t["co_can_cu"] for t in s["viec_can_lam"]] == [True, False]   # 99:59 is not in the transcript
    assert s["meta"]["unsupported_items"] == 1
    md = to_markdown(s)
    assert "không tìm thấy căn cứ" in md and "Người 1" in md


def test_map_reduce_on_long_meeting():
    long = [{"speaker": f"S{i % 3}", "start_time": i * 5.0, "end_time": i * 5.0 + 4, "words": "nội dung " * 20}
            for i in range(200)]
    assert len(chunk_lines(format_transcript(long), 6000)) > 1
    s = summarize(long, DummyLLM())
    assert s["meta"]["chunks"] > 1 and s["tom_tat"] == "Tóm tắt gộp."


def test_markdown_hides_string_null():
    from cocktail.summarize import to_markdown
    s = {"tom_tat": "x", "y_chinh": [], "viec_can_lam": [
        {"noi_dung": "làm A", "nguoi_phu_trach": "null", "thoi_han": "null", "thoi_diem": "00:05", "co_can_cu": True}]}
    md = to_markdown(s)
    assert "null" not in md and "chưa rõ" in md
