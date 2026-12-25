"""Meeting summary from a speaker-attributed transcript, with a local LLM.

Input : seglst (speaker, start_time, end_time, words), e.g. runs/x/seglst/<uri>.json
Output: {
  "tom_tat": "...",                                   # 3-5 sentence summary
  "y_chinh": [{"nguoi_noi": "Người 1", "noi_dung": "...", "thoi_diem": "03:12", "co_can_cu": true}],
  "viec_can_lam": [{"nguoi_phu_trach": "Người 2", "noi_dung": "...", "thoi_han": null,
                    "thoi_diem": "05:40", "co_can_cu": true}],
  "meta": {...}
}

Design choices (product + privacy):
- the model runs locally (default Qwen2.5-7B-Instruct, 4-bit), so meeting content
  never leaves the machine;
- the model must cite the timestamp of the line it used; `ground` checks that the
  timestamp exists in the transcript and marks unsupported items
  (co_can_cu = false) instead of silently trusting the LLM;
- long meetings are split into chunks (map), partial results are merged in code and
  only the overall summary is asked again (reduce).
"""

from __future__ import annotations

import json
import re

SYSTEM = (
    "Bạn là trợ lý tóm tắt biên bản cuộc họp tiếng Việt. Chỉ dùng thông tin có trong bản ghi; "
    "không suy đoán, không thêm chi tiết. Bản ghi do máy nhận dạng nên có thể sai chính tả: "
    "bỏ qua câu vô nghĩa. Trả lời DUY NHẤT một đối tượng JSON hợp lệ."
)

USER_TMPL = """Bản ghi cuộc họp (mỗi dòng: [phút:giây] Người nói: lời nói):
{transcript}

Hãy trả về JSON đúng dạng sau:
{{
  "tom_tat": "3-5 câu tóm tắt nội dung chính",
  "y_chinh": [{{"nguoi_noi": "Người k", "noi_dung": "ý chính người đó nêu", "thoi_diem": "mm:ss"}}],
  "viec_can_lam": [{{"nguoi_phu_trach": "Người k hoặc null", "noi_dung": "việc cần làm", "thoi_han": "nếu có nói, không thì null", "thoi_diem": "mm:ss"}}]
}}
"thoi_diem" phải là mốc thời gian của dòng trong bản ghi chứa thông tin đó. Nếu không có việc cần làm, để danh sách rỗng."""

REDUCE_TMPL = """Dưới đây là tóm tắt của từng phần trong một cuộc họp:
{parts}

Viết lại thành MỘT đoạn tóm tắt 3-5 câu cho cả cuộc họp. Trả về JSON: {{"tom_tat": "..."}}"""


def _mmss(t: float) -> str:
    m, s = divmod(int(round(t)), 60)
    return f"{m:02d}:{s:02d}"


def _sec(mmss: str | None) -> float | None:
    m = re.fullmatch(r"\s*(\d{1,3}):(\d{2})\s*", mmss or "")
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def speaker_names(seglst: list[dict]) -> dict[str, str]:
    order: list[str] = []
    for s in sorted(seglst, key=lambda s: s["start_time"]):
        if s["speaker"] not in order:
            order.append(s["speaker"])
    return {spk: f"Người {i + 1}" for i, spk in enumerate(order)}


def format_transcript(seglst: list[dict], names: dict[str, str] | None = None) -> list[str]:
    names = names or speaker_names(seglst)
    return [f"[{_mmss(s['start_time'])}] {names[s['speaker']]}: {s['words']}"
            for s in sorted(seglst, key=lambda s: s["start_time"]) if s.get("words", "").strip()]


def chunk_lines(lines: list[str], max_chars: int = 6000) -> list[list[str]]:
    chunks, cur, n = [], [], 0
    for l in lines:
        if cur and n + len(l) > max_chars:
            chunks.append(cur)
            cur, n = [], 0
        cur.append(l)
        n += len(l) + 1
    return chunks + ([cur] if cur else [])


def parse_json(text: str) -> dict:
    """First JSON object in the model output (models sometimes add prose or ``` fences)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        return {}
    depth = 0
    for i, ch in enumerate(text[start:], start):
        depth += ch == "{"
        depth -= ch == "}"
        if depth == 0:
            try:
                return json.loads(text[start:i + 1])
            except json.JSONDecodeError:
                return {}
    return {}


def ground(items: list[dict], seglst: list[dict], names: dict[str, str], tol: float = 5.0) -> list[dict]:
    """co_can_cu = the cited timestamp is within `tol` s of a transcript line (by the
    same speaker when one is named)."""
    starts = [(s["start_time"], names[s["speaker"]]) for s in seglst if s.get("words", "").strip()]
    out = []
    for it in items:
        if not isinstance(it, dict) or not str(it.get("noi_dung", "")).strip():
            continue
        t = _sec(it.get("thoi_diem"))
        who = it.get("nguoi_noi") or it.get("nguoi_phu_trach")
        ok = t is not None and any(abs(t - st) <= tol and (who in (None, "null", "") or "nguoi_noi" not in it or who == spk)
                                   for st, spk in starts)
        out.append({**it, "co_can_cu": bool(ok)})
    return out


class LocalLLM:
    def __init__(self, model: str = "Qwen/Qwen2.5-7B-Instruct", device: str | None = None, load_4bit: bool = True,
                 max_new_tokens: int = 900):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {"dtype": torch.float16}
        if load_4bit and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                               bnb_4bit_quant_type="nf4")
            except ImportError:
                pass
        kw["device_map"] = {"": device or (0 if torch.cuda.is_available() else "cpu")}
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        self.max_new_tokens = max_new_tokens
        self.name = model

    def __call__(self, system: str, user: str) -> str:
        import torch

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        n = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, n:], skip_special_tokens=True)


class DummyLLM:
    """Deterministic stand-in for tests: echoes the first line as summary and task."""

    name = "dummy"

    def __call__(self, system: str, user: str) -> str:
        if "tóm tắt của từng phần" in user:
            return '{"tom_tat": "Tóm tắt gộp."}'
        line = next((l for l in user.splitlines() if l.startswith("[")), "[00:00] Người 1: (trống)")
        ts, rest = line[1:6], line[8:]
        who, said = rest.split(": ", 1)
        return json.dumps({"tom_tat": f"Cuộc họp bắt đầu với: {said}",
                           "y_chinh": [{"nguoi_noi": who, "noi_dung": said, "thoi_diem": ts}],
                           "viec_can_lam": [{"nguoi_phu_trach": who, "noi_dung": said, "thoi_han": None, "thoi_diem": ts},
                                            {"nguoi_phu_trach": None, "noi_dung": "việc bịa ra", "thoi_han": None,
                                             "thoi_diem": "99:59"}]}, ensure_ascii=False)


def summarize(seglst: list[dict], llm, max_chars: int = 6000) -> dict:
    names = speaker_names(seglst)
    lines = format_transcript(seglst, names)
    if not lines:
        return {"tom_tat": "", "y_chinh": [], "viec_can_lam": [], "meta": {"model": llm.name, "chunks": 0}}
    parts = [parse_json(llm(SYSTEM, USER_TMPL.format(transcript="\n".join(c)))) for c in chunk_lines(lines, max_chars)]
    ideas = [i for p in parts for i in (p.get("y_chinh") or [])]
    todos = [i for p in parts for i in (p.get("viec_can_lam") or [])]
    if len(parts) == 1:
        summary = parts[0].get("tom_tat", "")
    else:
        joined = "\n".join(f"- {p.get('tom_tat', '')}" for p in parts if p.get("tom_tat"))
        summary = parse_json(llm(SYSTEM, REDUCE_TMPL.format(parts=joined))).get("tom_tat", joined)
    ideas, todos = ground(ideas, seglst, names), ground(todos, seglst, names)
    return {
        "tom_tat": summary,
        "y_chinh": ideas,
        "viec_can_lam": todos,
        "meta": {"model": llm.name, "chunks": len(parts), "lines": len(lines),
                 "unsupported_items": sum(not x["co_can_cu"] for x in ideas + todos)},
    }


def _present(v):
    """LLMs often write the string "null"/"None" instead of JSON null."""
    if v is None:
        return ""
    v = str(v).strip()
    return "" if v.lower() in ("", "null", "none", "n/a", "không rõ", "chưa rõ") else v


def to_markdown(s: dict) -> str:
    out = ["## Tóm tắt", s.get("tom_tat", "") or "_(trống)_", "", "## Ý chính"]
    for i in s.get("y_chinh", []):
        flag = "" if i["co_can_cu"] else " ⚠ không tìm thấy căn cứ"
        out.append(f"- **{i.get('nguoi_noi', '?')}** [{i.get('thoi_diem', '?')}]: {i['noi_dung']}{flag}")
    out += ["", "## Việc cần làm"]
    for i in s.get("viec_can_lam", []) or []:
        flag = "" if i["co_can_cu"] else " ⚠ không tìm thấy căn cứ"
        who = _present(i.get("nguoi_phu_trach")) or "chưa rõ"
        due = f", hạn: {_present(i.get('thoi_han'))}" if _present(i.get("thoi_han")) else ""
        out.append(f"- [ ] {i['noi_dung']} ({who}{due}) [{i.get('thoi_diem', '?')}]{flag}")
    if not s.get("viec_can_lam"):
        out.append("_(không có)_")
    return "\n".join(out) + "\n"
