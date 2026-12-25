"""Single-page web UI served by `cocktail serve` at GET /.

Plain HTML + JS, no build step and no external assets, so it works inside the Docker image
and behind a company proxy with no internet. It only talks to the REST API of the same
server (POST /v1/jobs, GET /v1/jobs/{id}, transcript download, DELETE), so it needs the
same X-API-Key as any other client. The key is kept in sessionStorage (cleared when the
tab closes), never in the page or the URL.
"""

PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cocktail-ASR · Phiên âm cuộc họp</title>
<style>
  :root { --bg:#f6f7f9; --card:#fff; --ink:#1d2330; --mute:#6b7280; --line:#e5e7eb;
          --acc:#d9480f; --acc2:#1c64b5; --ok:#2b8a3e; --warn:#c92a2a; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         background:var(--bg); color:var(--ink); }
  header { background:#1d2330; color:#fff; padding:14px 24px; display:flex; align-items:baseline; gap:14px; }
  header h1 { font-size:18px; margin:0; }
  header span { color:#aab2c0; font-size:13px; }
  main { max-width:1100px; margin:20px auto; padding:0 16px; display:grid; gap:16px;
         grid-template-columns: 340px 1fr; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }
  .card h2 { font-size:15px; margin:0 0 10px; }
  label { display:block; font-size:13px; color:var(--mute); margin:10px 0 4px; }
  input[type=text], input[type=password], input[type=number] { width:100%; padding:7px 9px;
         border:1px solid var(--line); border-radius:6px; font:inherit; }
  input[type=file] { width:100%; font-size:13px; }
  .chk { display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px; color:var(--ink); }
  button { font:inherit; border:0; border-radius:6px; padding:8px 14px; cursor:pointer; }
  .primary { background:var(--acc); color:#fff; width:100%; margin-top:14px; font-weight:600; }
  .primary:disabled { opacity:.5; cursor:default; }
  .ghost { background:#eef1f5; color:var(--ink); }
  .danger { background:#fdecec; color:var(--warn); }
  #status { margin-top:12px; font-size:13px; color:var(--mute); min-height:20px; }
  .bar { height:6px; background:#eef1f5; border-radius:3px; overflow:hidden; margin-top:6px; }
  .bar i { display:block; height:100%; width:0; background:var(--acc); transition:width .4s; }
  .stats { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
  .stat { background:#f3f5f8; border-radius:8px; padding:6px 10px; font-size:13px; }
  .stat b { display:block; font-size:16px; }
  table { width:100%; border-collapse:collapse; font-size:14px; }
  td { padding:6px 8px; border-top:1px solid var(--line); vertical-align:top; }
  td.t { color:var(--mute); white-space:nowrap; font-variant-numeric:tabular-nums; width:1%; }
  td.s { white-space:nowrap; font-weight:600; width:1%; }
  .tabs { display:flex; gap:6px; margin-bottom:10px; }
  .tabs button.on { background:var(--ink); color:#fff; }
  .flag { color:var(--warn); font-size:12px; margin-left:6px; }
  ul { margin:6px 0 0; padding-left:20px; }
  li { margin:4px 0; }
  .muted { color:var(--mute); font-size:13px; }
  .actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header><h1>Cocktail-ASR</h1><span>Phiên âm cuộc họp nhiều người nói tiếng Việt · xử lý tại máy chủ nội bộ</span></header>
<main>
  <section class="card">
    <h2>Tải bản ghi</h2>
    <label for="key">Khoá API (X-API-Key)</label>
    <input id="key" type="password" autocomplete="off" placeholder="khoá do quản trị cấp">
    <label for="file">Tệp ghi âm (wav, mp3, m4a, flac, ogg, webm; tối đa 200 MB)</label>
    <input id="file" type="file" accept="audio/*,video/*">
    <label for="nspk">Số người nói (để trống: tự xác định)</label>
    <input id="nspk" type="number" min="1" max="10" placeholder="tự động">
    <div style="margin-top:10px">
      <div class="chk"><input id="summ" type="checkbox" checked><label for="summ" style="margin:0;color:inherit">Tóm tắt cuộc họp (LLM cục bộ)</label></div>
      <div class="chk"><input id="sep" type="checkbox" checked><label for="sep" style="margin:0;color:inherit">Tách tiếng ở đoạn nói chồng</label></div>
      <div class="chk"><input id="red" type="checkbox" checked><label for="red" style="margin:0;color:inherit">Che số điện thoại, email, số định danh</label></div>
    </div>
    <button id="go" class="primary">Phiên âm</button>
    <div id="status"></div>
    <div class="bar"><i id="prog"></i></div>
    <p class="muted" style="margin-top:14px">Âm thanh bị xoá ngay khi xử lý xong. Kết quả tự xoá sau thời hạn lưu của máy chủ, hoặc khi bạn bấm “Xoá dữ liệu”.</p>
  </section>

  <section class="card" id="out" hidden>
    <div class="stats" id="stats"></div>
    <div class="tabs">
      <button class="ghost on" data-tab="sum">Biên bản</button>
      <button class="ghost" data-tab="tr">Bản ghi</button>
    </div>
    <div id="tab-sum"></div>
    <div id="tab-tr" hidden><table id="tr"></table></div>
    <div class="actions">
      <button class="ghost" id="dl-txt">Tải .txt</button>
      <button class="ghost" id="dl-srt">Tải .srt</button>
      <button class="danger" id="del">Xoá dữ liệu</button>
    </div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
const COLORS = ["#d9480f", "#1c64b5", "#2b8a3e", "#862e9c", "#c2255c", "#5c7cfa", "#e67700", "#0b7285"];
const STAGE = {queued: ["Đang chờ trong hàng đợi", 10], running: ["Đang xử lý", 25],
               transcribing: ["Đang phân tách người nói và nhận dạng", 50],
               summarizing: ["Đang tóm tắt", 85], done: ["Xong", 100], failed: ["Lỗi", 100]};
let jobId = null;

try { $("key").value = sessionStorage.getItem("ckey") || ""; } catch (e) {}
const key = () => $("key").value.trim();
const hdr = () => ({"X-API-Key": key()});
const fmt = (t) => { t = Math.max(0, t); const m = Math.floor(t / 60), s = Math.floor(t % 60);
                     return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0"); };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const status = (msg, pct) => { $("status").textContent = msg; if (pct != null) $("prog").style.width = pct + "%"; };

async function api(path, opts = {}) {
  const r = await fetch(path, {...opts, headers: {...hdr(), ...(opts.headers || {})}});
  if (!r.ok) { let d = ""; try { d = (await r.json()).detail; } catch (e) {} throw new Error(r.status + (d ? ": " + d : "")); }
  return r;
}

$("go").onclick = async () => {
  const f = $("file").files[0];
  if (!f) { status("Chọn một tệp ghi âm trước."); return; }
  try { sessionStorage.setItem("ckey", key()); } catch (e) {}
  const fd = new FormData();
  fd.append("file", f);
  if ($("nspk").value) fd.append("num_speakers", $("nspk").value);
  fd.append("summarize", $("summ").checked);
  fd.append("separate", $("sep").checked);
  fd.append("redact", $("red").checked);
  $("go").disabled = true; $("out").hidden = true;
  status("Đang tải lên " + f.name + " …", 5);
  try {
    const j = await (await api("/v1/jobs", {method: "POST", body: fd})).json();
    jobId = j.job_id; poll();
  } catch (e) { status("Không gửi được: " + e.message, 0); $("go").disabled = false; }
};

async function poll() {
  try {
    const j = await (await api("/v1/jobs/" + jobId)).json();
    const st = STAGE[j.stage] || STAGE[j.status] || [j.stage || j.status, 40];
    status(st[0] + " · job " + jobId, st[1]);
    if (j.status === "done") { show(j.result); $("go").disabled = false; return; }
    if (j.status === "failed") { status("Lỗi: " + j.error, 100); $("go").disabled = false; return; }
    setTimeout(poll, 1500);
  } catch (e) { status("Mất kết nối: " + e.message); $("go").disabled = false; }
}

function show(r) {
  const color = {}; let k = 0;
  for (const s of r.segments) if (!(s.speaker in color)) color[s.speaker] = COLORS[k++ % COLORS.length];
  const g = (r.guard && r.guard.asr) || {};
  const masked = Object.values((r.privacy && r.privacy.masked) || {}).reduce((a, b) => a + b, 0);
  const stats = [["Độ dài", fmt(r.duration)], ["Người nói", r.speakers], ["Đoạn chồng tiếng", r.overlap_regions],
                 ["Xử lý", r.timing.total + " s (RTF " + r.rtf + ")"],
                 ["Bộ lọc", (g.flagged || 0) + " lặp, " + (r.guard.nonspeech_dropped || 0) + " không phải lời"],
                 ["Đã che", masked + " mục"]];
  $("stats").innerHTML = stats.map(([a, b]) => `<div class="stat">${a}<b>${esc(b)}</b></div>`).join("");
  $("tr").innerHTML = r.segments.map((s) =>
    `<tr><td class="t">${fmt(s.start)}</td><td class="s" style="color:${color[s.speaker]}">${esc(s.speaker)}</td><td>${esc(s.text)}</td></tr>`).join("");
  const sm = r.summary;
  let h = "";
  if (!sm) h = `<p class="muted">${esc(r.summary_error || "Không yêu cầu tóm tắt.")}</p>`;
  else {
    const flag = (x) => x.co_can_cu === false ? '<span class="flag">⚠ không tìm thấy căn cứ</span>' : "";
    const who = (s) => `<b style="color:${color[s] || "inherit"}">${esc(s)}</b>`;
    h += `<h2>Tóm tắt</h2><p>${esc(sm.tom_tat)}</p>`;
    h += `<h2>Ý chính</h2><ul>` + (sm.y_chinh || []).map((y) =>
      `<li>${who(y.nguoi_noi)} <span class="muted">[${esc(y.thoi_diem)}]</span>: ${esc(y.noi_dung)}${flag(y)}</li>`).join("") + `</ul>`;
    const todo = sm.viec_can_lam || [];
    h += `<h2 style="margin-top:12px">Việc cần làm</h2>` + (todo.length ? `<ul>` + todo.map((v) =>
      `<li>${esc(v.noi_dung)} <span class="muted">(${esc(v.nguoi_phu_trach || "chưa rõ")}${v.thoi_han && v.thoi_han !== "null" ? ", hạn: " + esc(v.thoi_han) : ""}) [${esc(v.thoi_diem)}]</span>${flag(v)}</li>`).join("") + `</ul>` : `<p class="muted">(không có)</p>`);
  }
  $("tab-sum").innerHTML = h;
  $("out").hidden = false;
}

document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  $("tab-sum").hidden = b.dataset.tab !== "sum"; $("tab-tr").hidden = b.dataset.tab !== "tr";
});

async function download(fmtName) {
  try {
    const t = await (await api(`/v1/jobs/${jobId}/transcript?format=${fmtName}`)).text();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([t], {type: "text/plain;charset=utf-8"}));
    a.download = `bien-ban-${jobId}.${fmtName}`; a.click(); URL.revokeObjectURL(a.href);
  } catch (e) { status("Không tải được: " + e.message); }
}
$("dl-txt").onclick = () => download("txt");
$("dl-srt").onclick = () => download("srt");
$("del").onclick = async () => {
  if (!jobId) return;
  try { await api("/v1/jobs/" + jobId, {method: "DELETE"}); $("out").hidden = true;
        status("Đã xoá toàn bộ dữ liệu của job " + jobId + ".", 0); jobId = null; }
  catch (e) { status("Không xoá được: " + e.message); }
};
</script>
</body>
</html>
"""
