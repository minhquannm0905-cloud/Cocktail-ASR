"""Unit tests for the repetition guard and the non-speech filter (CPU, no models).

The bad strings are real outputs from the two field recordings (report, section 4.9)."""

import numpy as np

from cocktail import SAMPLE_RATE as SR
from cocktail.pipeline.guard import GuardedASR, NonSpeechFilter, TextGuard, collapse_repeats, compression_ratio

LAUGH = " ".join(["há"] * 65)                                       # 3.3 s turn, real_00001
HO = "hơ hơ hơ còn sao " + " ".join(["hơ"] * 118) + " " + " ".join(["hờ"] * 42)  # 4.0 s turn
BAY = "hai đẻ tám ạ " + " ".join(["bảy"] * 70) + " bản t"           # 4.4 s turn, real_00000
GOOD = [
    ("bây giờ mày đánh cái gì cũng được tại vì con bi đầu tiên không tính", 4.5),
    ("ê từ từ nhá", 0.8),
    ("thì em học vào đúng rồi thì em học vào mà đáng làm sao để mình thi toán học á", 4.6),
    ("ví dụ như khi đánh tên đình long để tìm kiếm thì cho ra kết quả nhiều khi không liên quan tới từ khóa", 6.0),
]


def test_flags_real_loops():
    g = TextGuard()
    assert g.is_bad(LAUGH, 3.3) and g.is_bad(HO, 4.0) and g.is_bad(BAY, 4.4)


def test_keeps_normal_speech():
    g = TextGuard()
    for text, dur in GOOD:
        assert not g.is_bad(text, dur), (text, compression_ratio(text))


def test_collapse():
    assert collapse_repeats(LAUGH) == "há"
    assert collapse_repeats("từ từ đi nhá") == "từ từ đi nhá"          # two repeats are normal Vietnamese
    assert collapse_repeats("tiếp tiếp tiếp ui trời ơi") == "tiếp ui trời ơi"
    assert collapse_repeats("a b a b a b c") == "a b c"


def test_clean_drops_pure_laughter_keeps_content():
    g = TextGuard()
    assert g.clean(LAUGH, 3.3) == ""
    assert g.clean(BAY, 4.4) == "hai đẻ tám ạ bảy bản t"


class _LoopASR:
    """First pass loops, second pass (redecode) is clean for one chunk and still loops for the other."""

    def __call__(self, chunks):
        return [LAUGH, GOOD[0][0], BAY]

    def redecode(self, chunks):
        return [LAUGH, "hai đẻ tám"]


def test_guarded_asr_flow():
    chunks = [np.zeros(int(3.3 * SR)), np.zeros(int(4.5 * SR)), np.zeros(int(4.4 * SR))]
    asr = GuardedASR(_LoopASR())
    out = asr(chunks)
    assert out == ["", GOOD[0][0], "hai đẻ tám"]
    assert asr.stats["flagged"] == 2 and asr.stats["dropped"] == 1 and asr.stats["redecoded_ok"] == 1


def test_nonspeech_filter_decision():
    # fake tagger: loud clips are "laughter", quiet ones "speech"
    def tagger(clips):
        return [{"speech": 0.1, "non_speech": 0.8, "top": "Laughter"} if np.abs(c).max() > 0.5
                else {"speech": 0.9, "non_speech": 0.05, "top": "Speech"} for c in clips]

    f = NonSpeechFilter(tagger=tagger)
    chunks = [np.full(int(2 * SR), 0.9, np.float32), np.full(int(12 * SR), 0.1, np.float32)]
    d = f.decide(chunks)
    assert [x.keep for x in d] == [False, True]
    assert f.stats == {"checked": 2, "dropped": 1}
