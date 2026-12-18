"""M4 console checks over GoldHEN's FTP server and the LAN API (HANDOFF.md M4 Checks A and B, and the M3 console check).

Needs PS4_IP (and PS4_FTP_PORT if not 2121), GoldHEN's FTP server on, and the two packages from
`python build_chat.py` / `python build_chat.py --vision` saved as build/DarkGarlic-1.21-novision.pkg and -vision.pkg.
Installing a package and starting the app are done by hand on the console (nothing here can do that).

  python console_m4.py prep novision    pkg -> /data/pkg/, API on at start (/data/garlic_api.txt = 1), no vistest file
      (install it with GoldHEN's Package Installer, start DarkGarlic, wait for the chat screen)
  python console_m4.py check novision   text answer at temperature 0 through the API -> out/console_novision.json
  python console_m4.py prep vision      same with the vision pkg, plus out/garlic_vistest_shapes.bin -> /data/garlic_vistest.bin
  python console_m4.py check vision     text answer, image request (M3: expects 400 vision_not_built), vision test lines
  python console_m4.py compare          Check A: both text answers must be identical
  python console_m4.py restore          /data/garlic_api.txt back to what it was before the first prep; vistest file removed
The console log (/data/ps4ai_log.txt) is saved as out/console_<build>_log.txt after each check.
"""
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import build as b  # noqa: E402  (ps4_ftp, PS4_IP)

OUT = HERE / "out"
PKGS = {k: ROOT / "build" / f"DarkGarlic-1.21-{k}.pkg" for k in ("novision", "vision")}
API_FILE, VISTEST, LOG, KEY_FILE = "/data/garlic_api.txt", "/data/garlic_vistest.bin", "/data/ps4ai_log.txt", "/data/garlic_api_key.txt"
BACKUP = OUT / "console_backup_garlic_api.txt"   # "<none>" when the console had no such file
QUESTION = "List the eight planets of the solar system in order from the Sun, one per line."


def ftp_get(ftp, path):
    buf = io.BytesIO()
    try:
        ftp.retrbinary(f"RETR {path}", buf.write)
    except Exception:   # noqa: BLE001  (missing file: GoldHEN answers 550)
        return None
    return buf.getvalue()


def ftp_put(ftp, path, data):
    ftp.storbinary(f"STOR {path}", io.BytesIO(data), blocksize=1 << 20)


def prep(build):
    pkg = PKGS[build]
    if not pkg.exists():
        sys.exit(f"missing {pkg}: build it first (see the docstring)")
    OUT.mkdir(exist_ok=True)
    ftp = b.ps4_ftp()
    if not BACKUP.exists():
        old = ftp_get(ftp, API_FILE)
        BACKUP.write_bytes(b"<none>" if old is None else old)
    remote = f"/data/pkg/DarkGarlic-1.21-{build}.pkg"
    with open(pkg, "rb") as f:
        ftp.storbinary(f"STOR {remote}", f, blocksize=1 << 20)
    ftp_put(ftp, API_FILE, b"1")
    if build == "vision":
        ftp_put(ftp, VISTEST, (OUT / "garlic_vistest_shapes.bin").read_bytes())
    else:
        try:
            ftp.delete(VISTEST)
        except Exception:   # noqa: BLE001
            pass
    ftp.quit()
    print(f"uploaded {remote}; API on at start; vistest {'on' if build == 'vision' else 'off'}.")
    print("On the console: install it with GoldHEN's Package Installer, start DarkGarlic, wait for the chat screen.")


def api(path, body=None, key=None, timeout=600):
    req = urllib.request.Request(f"http://{b.PS4_IP}:8080{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def check(build):
    ftp = b.ps4_ftp()
    key = (ftp_get(ftp, KEY_FILE) or b"").decode().strip() or None
    ftp.quit()
    for i in range(60):   # the start-up tests (vision test included) run before the API answers
        try:
            if api("/health", timeout=5)[0] == 200:
                break
        except OSError:
            pass
        time.sleep(10)
    else:
        sys.exit("the API did not answer /health in 10 minutes (is the app on the chat screen?)")
    res = {"build": build}
    st, txt = api("/v1/chat/completions", {"model": "darkgarlic", "temperature": 0, "max_tokens": 64, "stream": False,
                                            "messages": [{"role": "user", "content": QUESTION}]}, key)
    res["text_status"] = st
    res["text"] = json.loads(txt)["choices"][0]["message"]["content"] if st == 200 else txt
    print(f"text ({st}): {res['text']!r}")
    if build == "vision":
        png = base64.b64encode((HERE / "shapes.png").read_bytes()).decode()
        st, txt = api("/v1/chat/completions", {"model": "darkgarlic", "temperature": 0, "max_tokens": 16, "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Describe this image."},
                                         {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}]}]}, key)
        res["image_status"], res["image_body"] = st, txt
        ok = st == 400 and "vision_not_built" in txt
        print(f"M3 image request: {st} {'PASS (vision_not_built)' if ok else 'FAIL'}: {txt[:200]}")
    ftp = b.ps4_ftp()
    log = (ftp_get(ftp, LOG) or b"").decode("utf-8", "replace")
    ftp.quit()
    (OUT / f"console_{build}_log.txt").write_text(log, encoding="utf-8")
    res["log"] = [l for l in log.splitlines() if any(s in l for s in ("vision test", "GPU memory used", "API (L3)", "error", "rror:"))]
    print("\n".join(res["log"]) or "(no matching log lines)")
    (OUT / f"console_{build}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def compare():
    a, v = (json.loads((OUT / f"console_{k}.json").read_text(encoding="utf-8")) for k in ("novision", "vision"))
    same = a["text_status"] == v["text_status"] == 200 and a["text"] == v["text"]
    print(f"Check A (text greedy, with vs without -DGARLIC_VISION): {'IDENTICAL' if same else 'DIFFER'}")
    print(f"  novision: {a['text']!r}\n  vision  : {v['text']!r}")
    sys.exit(0 if same else 1)


def restore():
    ftp = b.ps4_ftp()
    if BACKUP.exists():
        old = BACKUP.read_bytes()
        if old == b"<none>":
            try:
                ftp.delete(API_FILE)
            except Exception:   # noqa: BLE001
                pass
        else:
            ftp_put(ftp, API_FILE, old)
        BACKUP.unlink()
    try:
        ftp.delete(VISTEST)
    except Exception:   # noqa: BLE001
        pass
    ftp.quit()
    print("restored /data/garlic_api.txt and removed /data/garlic_vistest.bin")


if __name__ == "__main__":
    cmd, arg = (sys.argv[1:] + [None, None])[:2]
    if cmd in ("prep", "check") and arg in PKGS:
        (prep if cmd == "prep" else check)(arg)
    elif cmd == "compare":
        compare()
    elif cmd == "restore":
        restore()
    else:
        sys.exit(__doc__)
