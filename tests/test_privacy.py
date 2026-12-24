from cocktail.privacy import redact, redact_segments


def test_masks_personal_data():
    cases = {
        "gọi anh số 0912 345 678 nhé": "gọi anh số [SĐT] nhé",
        "+84 912345678": "[SĐT]",
        "email là quan.nm@gmail.com": "email là [EMAIL]",
        "gửi qua quan a còng gmail chấm com": "gửi qua [EMAIL]",
        "số căn cước 001203004567 của em": "số căn cước [SỐ_ĐỊNH_DANH] của em",
        "số tài khoản không chín một hai ba bốn năm sáu bảy tám nhé": "số tài khoản [SỐ_ĐỌC] nhé",
    }
    for src, want in cases.items():
        assert redact(src)[0] == want, src


def test_leaves_ordinary_text():
    for t in ["bi đầu tiên không tính", "năm hai mươi hai", "họp lúc 9 giờ 30 ngày 26 12 2026",
              "năm một chín tám bảy", "ba bốn người"]:
        assert redact(t)[0] == t, t


def test_segments_counts():
    segs, n = redact_segments([{"words": "số 0912345678"}, {"words": "mail a@b.vn và 0987654321"}])
    assert n == {"SĐT": 2, "EMAIL": 1}
    assert segs[1]["words"] == "mail [EMAIL] và [SĐT]"
