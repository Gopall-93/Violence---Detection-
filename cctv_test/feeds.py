"""
Public CCTV sources for testing.

Caltrans (California DOT) publishes its live traffic cameras as public
HLS streams, with an official list of individual links:
    https://cwwp2.dot.ca.gov/vm/streamlist.htm
Caltrans states website content is public domain / a public service; see
https://dot.ca.gov/conditions-of-use. Use one stream at a time, for testing.

Only use cameras whose owners publish them for public viewing. Do NOT use
directories of unsecured private cameras (e.g. Insecam) — that is a privacy
violation and may be illegal.

CLI:
    python feeds.py                      # list cameras (cached index)
    python feeds.py --search "san diego" # filter
    python feeds.py --probe 5 --search "sacramento"  # test which streams play
"""

import argparse
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "feeds_cache.json")
CUSTOM = os.path.join(HERE, "my_sources.txt")
INDEX_URL = "https://cwwp2.dot.ca.gov/vm/streamlist.htm"
UA = {"User-Agent": "Mozilla/5.0 (FYP violence-detection test harness)"}


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:       # definite answer (e.g. offline cam)
                raise
            if attempt == 2:
                raise
            time.sleep(1.5)
        except Exception:
            # Caltrans' server sometimes closes TLS abruptly; retry.
            if attempt == 2:
                raise
            time.sleep(1.5)


def fetch_caltrans_index(force=False, max_age_days=7):
    """Return [{name, route, county, city, page}] (cached for a week)."""
    if not force and os.path.exists(CACHE):
        if time.time() - os.path.getmtime(CACHE) < max_age_days * 86400:
            with open(CACHE, encoding="utf-8") as f:
                return json.load(f)

    page = _get(INDEX_URL)
    rows = re.findall(r"<tr>(.*?)</tr>", page, flags=re.S)
    cams = []
    for row in rows:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        link = re.search(r'href="([^"]+)">([^<]+)</a>', row)
        if len(cells) < 4 or not link:
            continue
        strip = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
        cams.append({
            "name": html.unescape(link.group(2)).strip(),
            "route": strip(cells[0]),
            "county": strip(cells[1]),
            "city": strip(cells[2]),
            "page": link.group(1).replace("http://", "https://"),
        })

    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(cams, f, indent=0)
    return cams


def resolve_stream(page_url):
    """Camera page -> HLS playlist URL."""
    page = _get(page_url)
    m = re.search(r'videoStreamURL\s*=\s*"([^"]+\.m3u8[^"]*)"', page) or \
        re.search(r'(https?://[^"\'<> ]+\.m3u8[^"\'<> ]*)', page)
    if not m:
        raise ValueError(f"No video stream on {page_url} (camera may be stills-only)")
    return m.group(1)


def check_online(cam, timeout=12):
    """
    Lightweight liveness check (no video decoding):
    camera page -> playlist.m3u8 -> chunklist must list media segments.
    Offline Caltrans cameras answer the playlist with HTTP 404.
    Returns the stream URL if live, else None. Caches the URL on `cam`.
    """
    try:
        url = cam.get("stream") or resolve_stream(cam["page"])
        cam["stream"] = url
        playlist = _get(url, timeout=timeout)
        if "#EXTM3U" not in playlist:
            return None
        variants = [l.strip() for l in playlist.splitlines()
                    if l.strip() and not l.startswith("#")]
        if not variants:
            return None
        media = variants[0]
        if media.endswith(".m3u8"):           # master -> chunklist
            base = url.rsplit("/", 1)[0]
            chunk = _get(media if media.startswith("http") else f"{base}/{media}",
                         timeout=timeout)
            if not any(l.strip() and not l.startswith("#") for l in chunk.splitlines()):
                return None
        return url
    except Exception:
        return None


def load_custom_sources():
    """my_sources.txt: one per line, 'Label | url-or-path' or just the url."""
    out = []
    if not os.path.exists(CUSTOM):
        return out
    with open(CUSTOM, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                label, src = [p.strip() for p in line.split("|", 1)]
            else:
                label, src = line, line
            out.append({"name": label, "source": src})
    return out


def label(cam):
    return f"{cam['city']} ({cam['county']}) — {cam['name']}"


def probe(source, seconds=4.0):
    """Can we read frames? Returns (ok, fps, (w, h))."""
    from stream_capture import StreamCapture
    result = {"ok": False}

    def worker():
        try:
            cap = StreamCapture(source, open_timeout=15)
            t = time.monotonic()
            n = 0
            while time.monotonic() - t < seconds:
                ok, _ = cap.read()
                if not ok:
                    break
                n += 1
            result.update(ok=n > 5, fps=cap.fps, size=(cap.width, cap.height), n=n)
            cap.release()
        except Exception as exc:
            result["error"] = str(exc).splitlines()[0]

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    th.join(seconds + 25)
    return result


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", default="")
    ap.add_argument("--probe", type=int, default=0,
                    help="test the first N matching streams (one at a time)")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()

    cams = fetch_caltrans_index(force=a.refresh)
    q = a.search.lower()
    hits = [c for c in cams if q in label(c).lower() or q in c["route"].lower()]
    print(f"{len(hits)} of {len(cams)} Caltrans cameras match '{a.search}'")
    for c in hits[: max(a.probe, 25)]:
        line = f"  {label(c)}"
        if a.probe and hits.index(c) < a.probe:
            try:
                url = resolve_stream(c["page"])
                r = probe(url)
                line += (f"\n      OK  {r['size'][0]}x{r['size'][1]} @ {r['fps']:.0f} fps  {url}"
                         if r.get("ok") else f"\n      FAIL {r.get('error', '')}  {url}")
            except Exception as exc:
                line += f"\n      FAIL {exc}"
        print(line)
