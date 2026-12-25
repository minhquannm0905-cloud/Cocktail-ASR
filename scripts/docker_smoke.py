"""Smoke test for the Docker image (used by .github/workflows/docker.yml).

Talks to a running container over HTTP, like any client would, using only the standard
library so it runs on a bare CI runner:

    python scripts/docker_smoke.py --url http://localhost:8000 --key ci-key --container svc \
        [--screenshot ui]          # also drive the web UI with Playwright and save PNGs

Checks: web UI page, auth (401 without key), upload -> poll -> result, transcript download,
the uploaded audio is gone from the container after the job, the service runs as non-root,
DELETE removes the job. Writes smoke.json and exits non-zero on the first failed check.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave

RESULTS: dict = {}


def check(name: str, ok: bool, detail=None):
    RESULTS[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail is not None else ""))
    if not ok:
        json.dump(RESULTS, open("smoke.json", "w"), indent=1, ensure_ascii=False)
        sys.exit(1)


def demo_wav(path: str | None = None) -> bytes:
    """~25 s of tone bursts separated by silence (two alternating 'voices')."""
    sr, out = 16000, io.BytesIO()
    frames = bytearray()
    for k in range(10):
        f = 170 if k % 2 == 0 else 240
        n = int(2.0 * sr)
        for i in range(n):
            w = 0.5 - 0.5 * math.cos(2 * math.pi * i / n)
            frames += struct.pack("<h", int(9000 * w * math.sin(2 * math.pi * f * i / sr)))
        frames += b"\x00\x00" * int(0.5 * sr)
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(bytes(frames))
    if path:
        open(path, "wb").write(out.getvalue())
    return out.getvalue()


def req(url, method="GET", key=None, data=None, ctype=None):
    h = {}
    if key:
        h["X-API-Key"] = key
    if ctype:
        h["Content-Type"] = ctype
    r = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def multipart(fields: dict, file_name: str, file_bytes: bytes):
    b = uuid.uuid4().hex
    body = bytearray()
    for k, v in fields.items():
        body += f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    body += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\n"
             "Content-Type: audio/wav\r\n\r\n").encode() + file_bytes + b"\r\n"
    body += f"--{b}--\r\n".encode()
    return bytes(body), f"multipart/form-data; boundary={b}"


def api_checks(url, key, container):
    s, body = req(url + "/")
    check("web UI page served", s == 200 and b"/v1/jobs" in body, s)
    s, _ = req(url + "/healthz")
    check("healthz", s == 200, s)

    wav = demo_wav()
    data, ctype = multipart({"summarize": "true"}, "demo.wav", wav)
    s, _ = req(url + "/v1/jobs", "POST", data=data, ctype=ctype)
    check("upload without key rejected", s == 401, s)
    bad, bad_type = multipart({}, "x.exe", b"MZ")
    s, _ = req(url + "/v1/jobs", "POST", key=key, data=bad, ctype=bad_type)
    check("unsupported file type rejected", s == 415, s)

    t0 = time.time()
    s, body = req(url + "/v1/jobs", "POST", key=key, data=data, ctype=ctype)
    check("upload accepted", s == 202, s)
    jid = json.loads(body)["job_id"]
    for _ in range(300):
        s, body = req(f"{url}/v1/jobs/{jid}", key=key)
        j = json.loads(body)
        if j["status"] in ("done", "failed"):
            break
        time.sleep(1)
    check("job finished", j["status"] == "done", j.get("error") or j["status"])
    r = j["result"]
    check("result has segments and summary", bool(r["segments"]) and r.get("summary") is not None,
          f"{len(r['segments'])} segments, {r['speakers']} speakers, {time.time() - t0:.1f} s")

    s, body = req(f"{url}/v1/jobs/{jid}/transcript?format=srt", key=key)
    check("srt transcript", s == 200 and b"-->" in body, s)

    if container:
        ls = subprocess.run(["docker", "exec", container, "ls", f"/data/{jid}"], capture_output=True, text=True)
        files = ls.stdout.split()
        check("uploaded audio deleted after the job", not any(f.startswith("input") for f in files), files)
        uid = subprocess.run(["docker", "exec", container, "id", "-u"], capture_output=True, text=True).stdout.strip()
        check("service runs as non-root", uid not in ("", "0"), f"uid {uid}")

    s, _ = req(f"{url}/v1/jobs/{jid}", "DELETE", key=key)
    check("delete job", s == 204, s)
    s, _ = req(f"{url}/v1/jobs/{jid}", key=key)
    check("deleted job is gone", s == 404, s)


def screenshots(url, key, prefix):
    from playwright.sync_api import sync_playwright

    demo_wav("demo.wav")
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1200, "height": 860}, device_scale_factor=1.5)
        pg.goto(url + "/")
        pg.fill("#key", key)
        pg.set_input_files("#file", "demo.wav")
        pg.click("#go")
        pg.wait_for_selector("#out:not([hidden])", timeout=300_000)
        pg.screenshot(path=f"{prefix}_summary.png", full_page=True)
        pg.click("button[data-tab=tr]")
        pg.screenshot(path=f"{prefix}_transcript.png", full_page=True)
        check("web UI end to end", "Xong" in pg.inner_text("#status"), pg.inner_text("#status"))
        b.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--container", default=None, help="docker container name, for in-container checks")
    ap.add_argument("--screenshot", default=None, help="prefix for web UI screenshots (needs playwright)")
    a = ap.parse_args()
    if a.screenshot:
        screenshots(a.url, a.key, a.screenshot)
    else:
        api_checks(a.url.rstrip("/"), a.key, a.container)
    json.dump(RESULTS, open("smoke.json" if not a.screenshot else "smoke_ui.json", "w"), indent=1, ensure_ascii=False)
