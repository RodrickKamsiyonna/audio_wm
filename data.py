from collections import Counter
import json
import math
import os
from pathlib import Path
import queue
import random
import shutil
import struct
import subprocess
import tarfile
import threading
import time
from typing import Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import torchaudio
from tqdm import tqdm

try:
    import soundfile as sf
except ImportError:
    sf = None


OPENSLR_BASE_URL = "https://www.openslr.org/resources/12"
ELDA_BASE_URL = "https://openslr.elda.org/resources/12"
HIFITTS2_HF_BASE = "https://huggingface.co/datasets/nvidia/hifitts-2/resolve/main"


class ProgressStream:
    def __init__(self, stream, pbar: tqdm):
        self.stream = stream
        self.pbar = pbar

    def read(self, size: int = -1) -> bytes:
        chunk = self.stream.read(size)
        if chunk:
            self.pbar.update(len(chunk))
        return chunk


def _ensure_cli_tools(tools: Tuple[str, ...]) -> None:
    missing = [t for t in tools if shutil.which(t) is None]
    if not missing or shutil.which("apt-get") is None:
        return
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        return
    pkg_map = {"aria2c": "aria2", "pigz": "pigz", "ffmpeg": "ffmpeg", "curl": "curl"}
    pkgs = sorted({pkg_map[t] for t in missing if t in pkg_map})
    if not pkgs:
        return
    try:
        subprocess.run(
            ["apt-get", "update", "-qq"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", *pkgs],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def _download_file_fast(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    _ensure_cli_tools(("aria2c", "curl"))
    if shutil.which("aria2c") is not None:
        subprocess.run(
            [
                "aria2c",
                "-x", "16",
                "-s", "16",
                "-k", "4M",
                "--file-allocation=none",
                "--continue=true",
                "--max-tries=5",
                "--retry-wait=3",
                "--summary-interval=10",
                "-d", str(dest.parent),
                "-o", dest.name,
                url,
            ],
            check=True,
        )
        return
    if shutil.which("curl") is not None:
        subprocess.run(
            ["curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(dest), url],
            check=True,
        )
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1024 * 1024)


def _normalize_archive_url(url: str) -> str:
    # Skip http -> https redirect chain on archive.org (saves 2 round-trips per chapter)
    if url.startswith("http://www.archive.org/"):
        return "https://archive.org/" + url[len("http://www.archive.org/"):]
    if url.startswith("http://archive.org/"):
        return "https://archive.org/" + url[len("http://archive.org/"):]
    return url


def _read_ready_manifest(manifest_path: Path) -> Tuple[List[Dict], float]:
    entries: List[Dict] = []
    total_sec = 0.0
    if not manifest_path.exists():
        return entries, total_sec
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            entries.append(item)
            total_sec += float(item["duration"])
    return entries, total_sec


def _index_hifitts2_chapters(chapters_json: Path) -> List[Tuple[int, float]]:
    """Stream-index chapters JSONL without loading all 1.96 GB into RAM.

    Returns list of (byte_offset, valid_utterance_duration_sec).
    """
    index: List[Tuple[int, float]] = []
    with open(chapters_json, "rb") as f:
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            utts = rec.get("utterances")
            if not utts or not rec.get("url"):
                continue
            dur = sum(float(u.get("duration", 0.0)) for u in utts)
            if dur > 0.0:
                index.append((pos, dur))
    return index


def _get_flac_duration(
    flac_path: Path,
    expected_sr: Optional[int] = None,
) -> Optional[float]:
    """Return exact FLAC duration in seconds (and verify sample rate) without hardcoding fallbacks."""
    if sf is not None:
        try:
            info = sf.info(str(flac_path))
            if info.frames > 0 and info.samplerate > 0:
                if expected_sr is not None and info.samplerate != expected_sr:
                    return None
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass

    # Pure-stdlib RFC 9639 FLAC STREAMINFO header parse (fast fallback when soundfile isn't installed)
    try:
        with open(flac_path, "rb") as f:
            header = f.read(26)
        if len(header) == 26 and header[:4] == b"fLaC" and (header[4] & 0x7F) == 0:
            packed = struct.unpack(">Q", header[18:26])[0]
            sr = (packed >> 44) & 0xFFFFF
            total_samples = packed & 0xFFFFFFFFF
            if sr > 0 and total_samples > 0:
                if expected_sr is not None and sr != expected_sr:
                    return None
                return float(total_samples) / float(sr)
    except Exception:
        pass

    if shutil.which("ffprobe") is not None:
        try:
            res = subprocess.run(
                [
                    "ffprobe",
                    "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=sample_rate,duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    str(flac_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2:
                sr = int(float(lines[0]))
                dur = float(lines[1])
                if sr > 0 and dur > 0.0:
                    if expected_sr is not None and sr != expected_sr:
                        return None
                    return dur
        except Exception:
            pass

    return None


def _transcode_chapter_mp3(
    mp3_path: Path,
    flac_path: Path,
    sample_rate: int,
) -> Tuple[Optional[float], Optional[str]]:
    """Transcode a chapter MP3 to mono FLAC at target sample_rate (fast compression level 0)."""
    if flac_path.exists() and flac_path.stat().st_size > 1024:
        dur = _get_flac_duration(flac_path, expected_sr=sample_rate)
        if dur is not None:
            return dur, None
        flac_path.unlink(missing_ok=True)

    if not mp3_path.exists() or mp3_path.stat().st_size < 1024:
        return None, "missing_mp3"

    flac_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_flac = flac_path.with_suffix(".tmp.flac")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-threads", "1",
                "-i", str(mp3_path),
                "-vn",
                "-ac", "1",
                "-ar", str(sample_rate),
                "-c:a", "flac",
                "-compression_level", "0",
                str(tmp_flac),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(tmp_flac, flac_path)
        dur = _get_flac_duration(flac_path, expected_sr=sample_rate)
        if dur is None or dur <= 0.0:
            flac_path.unlink(missing_ok=True)
            return None, "probe_failed"
        return dur, None
    except Exception:
        tmp_flac.unlink(missing_ok=True)
        flac_path.unlink(missing_ok=True)
        return None, "ffmpeg_err"
    finally:
        mp3_path.unlink(missing_ok=True)


def _download_one_chapter(
    url: str,
    out_path: Path,
    use_curl: bool,
    stop_event: threading.Event,
) -> Tuple[bool, int, str]:
    """Download a single chapter MP3 with fast stall detection and HTTP status reporting."""
    if stop_event.is_set():
        return False, 0, "stopped"

    part_path = out_path.with_suffix(out_path.suffix + ".part")
    part_path.unlink(missing_ok=True)

    if use_curl:
        proc: Optional[subprocess.Popen] = None
        try:
            proc = subprocess.Popen(
                [
                    "curl",
                    "-sSL",
                    "--connect-timeout", "15",
                    "--speed-limit", "16384",
                    "--speed-time", "20",
                    "--max-time", "180",
                    "--retry", "1",
                    "--retry-delay", "2",
                    "-A", "HiFiTTS2-Downloader/1.0",
                    "-o", str(part_path),
                    "-w", "%{http_code} %{size_download}",
                    url,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            stdout = ""
            while True:
                if stop_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    part_path.unlink(missing_ok=True)
                    return False, 0, "stopped"
                try:
                    stdout, _ = proc.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue

            parts = stdout.strip().split()
            code = parts[0] if parts else "000"
            size_dl = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            if proc.returncode == 0 and code == "200" and part_path.exists() and part_path.stat().st_size >= 1024:
                if size_dl <= 0:
                    size_dl = part_path.stat().st_size
                os.replace(part_path, out_path)
                return True, size_dl, "ok"

            part_path.unlink(missing_ok=True)
            if proc.returncode == 28:
                return False, 0, "timeout"
            if code.isdigit() and code != "000":
                return False, 0, f"http_{code}"
            return False, 0, f"curl_{proc.returncode}"
        except Exception:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            part_path.unlink(missing_ok=True)
            return False, 0, "curl_exc"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "HiFiTTS2-Downloader/1.0"})
        size_dl = 0
        with urllib.request.urlopen(req, timeout=30) as resp, open(part_path, "wb") as fp:
            while not stop_event.is_set():
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
                size_dl += len(chunk)
        if stop_event.is_set() or size_dl < 1024:
            part_path.unlink(missing_ok=True)
            return False, 0, "stopped" if stop_event.is_set() else "empty"
        os.replace(part_path, out_path)
        return True, size_dl, "ok"
    except urllib.error.HTTPError as exc:
        part_path.unlink(missing_ok=True)
        return False, 0, f"http_{exc.code}"
    except TimeoutError:
        part_path.unlink(missing_ok=True)
        return False, 0, "timeout"
    except Exception:
        part_path.unlink(missing_ok=True)
        return False, 0, "urllib_err"


def fast_download_hifitts2(
    data_root: str,
    subset: str = "22khz",
    target_hours: float = 1500.0,
    sample_rate: int = 16000,
    seed: int = 42,
    download_workers: int = 32,
    batch_chapters: int = 128,
) -> Path:
    """Fast resumable downloader for an N-hour subset of nvidia/hifitts-2.

    1. Downloads chapters_{subset}.json from Hugging Face (aria2c if available, else curl).
    2. Stream-indexes chapters (low RAM) and shuffles across all ~5k LibriVox speakers.
    3. Runs a pipelined producer-consumer pool: parallel single-stream chapter downloads
       (avoiding batch barriers and Archive.org multi-connection throttling) immediately feed
       parallel ffmpeg workers producing mono FLAC at `sample_rate` (level 0), deleting temp
       MP3s immediately and flushing the seekable utterance manifest up to `target_hours`.
    """
    del batch_chapters  # kept for backwards-compatible signature; pipeline is now fully streaming
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / f"manifest_{subset}_{int(round(target_hours))}h_{sample_rate}hz.jsonl"
    target_sec = target_hours * 3600.0

    existing_entries, collected_sec = _read_ready_manifest(manifest_path)
    if collected_sec >= target_sec * 0.995:
        print(
            f"[HiFiTTS-2] Ready: {len(existing_entries):,} utterances "
            f"({collected_sec / 3600.0:.2f}h) at {manifest_path}",
            flush=True,
        )
        return manifest_path

    if sf is None:
        print(
            "[HiFiTTS-2] Warning: 'soundfile' is not installed; using FLAC header probing. "
            "Run 'pip install -r requirements.txt' for fast O(1) audio seeking during training.",
            flush=True,
        )

    _ensure_cli_tools(("aria2c", "ffmpeg", "curl"))
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to transcode HiFiTTS-2 LibriVox MP3 chapters.")

    chapters_json = root / f"chapters_{subset}.json"
    hf_url = f"{HIFITTS2_HF_BASE}/{subset}/chapters_{subset}.json"
    if not chapters_json.exists() or chapters_json.stat().st_size == 0:
        print(f"[HiFiTTS-2] Downloading chapter metadata from {hf_url} ...", flush=True)
        _download_file_fast(hf_url, chapters_json)

    print(f"[HiFiTTS-2] Indexing {chapters_json.name} ...", flush=True)
    chapter_index = _index_hifitts2_chapters(chapters_json)
    rng = random.Random(seed)
    rng.shuffle(chapter_index)

    audio_dir = root / f"chapters_{sample_rate}hz"
    tmp_dir = root / "_tmp_mp3"
    audio_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    done_chapters = {e["chapter_rel"] for e in existing_entries}
    dl_workers_n = max(1, download_workers)
    ffmpeg_workers_n = max(1, min(os.cpu_count() or 8, dl_workers_n))
    use_curl = shutil.which("curl") is not None
    dl_backend = "curl" if use_curl else "urllib"
    print(
        f"[HiFiTTS-2] Pipeline: {dl_workers_n} {dl_backend} downloaders -> "
        f"{ffmpeg_workers_n} ffmpeg workers (target {target_hours:.1f}h, "
        f"resume {collected_sec / 3600.0:.2f}h, {len(chapter_index):,} chapters indexed)",
        flush=True,
    )

    dl_queue: queue.Queue = queue.Queue(maxsize=max(dl_workers_n * 2, 16))
    tc_queue: queue.Queue = queue.Queue(maxsize=max(ffmpeg_workers_n * 3, 16))
    res_queue: queue.Queue = queue.Queue()

    stop_event = threading.Event()
    feeder_done = threading.Event()
    dl_done = threading.Event()
    tc_done = threading.Event()

    stats_lock = threading.Lock()
    stats = {"dl_ok": 0, "dl_fail": 0, "dl_bytes": 0, "ch_ok": 0, "ch_fail": 0, "reused": 0}
    fail_reasons: Counter = Counter()
    remaining_dl = [dl_workers_n]
    remaining_tc = [ffmpeg_workers_n]
    t_start = time.monotonic()

    def _put_with_stop(q: queue.Queue, item) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _feeder(ch_f) -> None:
        seen_rels = set(done_chapters)
        try:
            for idx, (byte_off, _est_dur) in enumerate(chapter_index):
                if stop_event.is_set():
                    break
                ch_f.seek(byte_off)
                rec = json.loads(ch_f.readline())
                rel = rec.get("chapter_filepath", "")
                if not rel or rel in seen_rels:
                    continue
                seen_rels.add(rel)
                flac_path = audio_dir / rel
                mp3_path = tmp_dir / f"ch_{idx}.mp3"
                job = (rec, mp3_path, flac_path)
                if flac_path.exists() and flac_path.stat().st_size > 1024:
                    with stats_lock:
                        stats["reused"] += 1
                    if not _put_with_stop(tc_queue, job):
                        break
                else:
                    if not _put_with_stop(dl_queue, job):
                        break
        finally:
            feeder_done.set()

    def _dl_worker() -> None:
        try:
            while not stop_event.is_set():
                try:
                    rec, mp3_path, flac_path = dl_queue.get(timeout=0.2)
                except queue.Empty:
                    if feeder_done.is_set():
                        break
                    continue
                url = _normalize_archive_url(rec["url"])
                ok, nbytes, status = _download_one_chapter(url, mp3_path, use_curl, stop_event)
                with stats_lock:
                    if ok:
                        stats["dl_ok"] += 1
                        stats["dl_bytes"] += nbytes
                    elif status != "stopped":
                        stats["dl_fail"] += 1
                        fail_reasons[status] += 1
                if ok:
                    if not _put_with_stop(tc_queue, (rec, mp3_path, flac_path)):
                        mp3_path.unlink(missing_ok=True)
        finally:
            with stats_lock:
                remaining_dl[0] -= 1
                if remaining_dl[0] == 0:
                    dl_done.set()

    def _tc_worker() -> None:
        try:
            while not stop_event.is_set():
                try:
                    rec, mp3_path, flac_path = tc_queue.get(timeout=0.2)
                except queue.Empty:
                    if dl_done.is_set() and feeder_done.is_set():
                        break
                    continue
                actual_dur, err = _transcode_chapter_mp3(mp3_path, flac_path, sample_rate)
                res_queue.put((rec, flac_path, actual_dur, err))
        finally:
            with stats_lock:
                remaining_tc[0] -= 1
                if remaining_tc[0] == 0:
                    tc_done.set()

    def _format_postfix() -> str:
        elapsed = max(1e-3, time.monotonic() - t_start)
        with stats_lock:
            mbps = (stats["dl_bytes"] / (1024 * 1024)) / elapsed
            ch_ok = stats["ch_ok"]
            dl_fail = stats["dl_fail"]
            ch_fail = stats["ch_fail"]
            top_err = fail_reasons.most_common(2)
        parts = [f"ch={ch_ok}", f"dl={mbps:.1f}MB/s", f"q={tc_queue.qsize()}"]
        total_fail = dl_fail + ch_fail
        if total_fail > 0:
            err_str = ",".join(f"{k}:{v}" for k, v in top_err)
            parts.append(f"fail={total_fail}({err_str})")
        return " ".join(parts)

    threads: List[threading.Thread] = []
    with open(chapters_json, "rb") as ch_f, open(manifest_path, "a", encoding="utf-8") as mf:
        pbar = tqdm(
            total=target_hours,
            initial=collected_sec / 3600.0,
            unit="h",
            desc=f"HiFiTTS-2 ({subset} -> {sample_rate}Hz)",
            dynamic_ncols=True,
        )
        t_feeder = threading.Thread(target=_feeder, args=(ch_f,), daemon=True)
        t_feeder.start()
        threads.append(t_feeder)
        for _ in range(dl_workers_n):
            t = threading.Thread(target=_dl_worker, daemon=True)
            t.start()
            threads.append(t)
        for _ in range(ffmpeg_workers_n):
            t = threading.Thread(target=_tc_worker, daemon=True)
            t.start()
            threads.append(t)

        last_refresh = 0.0
        try:
            while not (tc_done.is_set() and res_queue.empty()):
                try:
                    rec, flac_p, actual_dur, err = res_queue.get(timeout=0.5)
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_refresh >= 1.0:
                        pbar.set_postfix_str(_format_postfix(), refresh=True)
                        last_refresh = now
                    continue

                if actual_dur is None:
                    with stats_lock:
                        stats["ch_fail"] += 1
                        if err:
                            fail_reasons[err] += 1
                    continue

                rel = rec["chapter_filepath"]
                if rel in done_chapters:
                    continue
                utts = rec.get("utterances", [])
                valid_utts = [
                    (
                        float(u["offset"]),
                        float(u["duration"]),
                        str(u.get("audio_filepath", "")),
                        str(u.get("normalized_text") or u.get("text") or ""),
                    )
                    for u in utts
                    if float(u["duration"]) > 0.5 and float(u["offset"]) < actual_dur - 0.5
                ]
                if not valid_utts:
                    continue
                span_start = min(o for o, _, _, _ in valid_utts)
                span_end = min(actual_dur, max(o + d for o, d, _, _ in valid_utts))
                added_sec = 0.0
                for off, dur, audio_fp, utt_text in valid_utts:
                    clamped_dur = min(dur, max(0.0, actual_dur - off))
                    if clamped_dur <= 0.5:
                        continue
                    entry = {
                        "chapter_rel": rel,
                        "chapter_path": str(flac_p),
                        "offset": off,
                        "duration": clamped_dur,
                        "span_start": span_start,
                        "span_end": span_end,
                    }
                    if audio_fp:
                        entry["audio_filepath"] = audio_fp
                    if utt_text:
                        entry["text"] = utt_text
                    mf.write(json.dumps(entry) + "\n")
                    added_sec += clamped_dur
                mf.flush()
                done_chapters.add(rel)
                collected_sec += added_sec
                with stats_lock:
                    stats["ch_ok"] += 1
                pbar.set_postfix_str(_format_postfix(), refresh=False)
                pbar.update(added_sec / 3600.0)
                last_refresh = time.monotonic()
                if collected_sec >= target_sec:
                    stop_event.set()
                    break
        finally:
            stop_event.set()
            for t in threads:
                t.join(timeout=5.0)
            pbar.set_postfix_str(_format_postfix(), refresh=True)
            pbar.close()

    shutil.rmtree(tmp_dir, ignore_errors=True)
    summary = (
        f"[HiFiTTS-2] Finished preparing {collected_sec / 3600.0:.2f}h "
        f"({len(done_chapters):,} chapters, reused {stats['reused']:,}, "
        f"failed {stats['dl_fail'] + stats['ch_fail']:,}"
    )
    if fail_reasons:
        summary += f" {dict(fail_reasons)}"
    summary += f") -> {manifest_path}"
    print(summary, flush=True)
    return manifest_path


def has_audio_files(data_root: str) -> bool:
    root = Path(data_root)
    if not root.exists():
        return False
    return next(root.rglob("*.flac"), None) is not None


def download_librispeech(data_root: str, subset: str = "train-clean-360") -> None:
    root = Path(data_root)
    subset_dir = root / "LibriSpeech" / subset
    if has_audio_files(str(subset_dir)) or has_audio_files(data_root):
        return
    root.mkdir(parents=True, exist_ok=True)
    url = f"{OPENSLR_BASE_URL}/{subset}.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        total_bytes = int(resp.headers.get("Content-Length", 0))
        with tqdm(
            total=total_bytes or None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading & extracting {subset}",
            dynamic_ncols=True,
        ) as pbar:
            stream = ProgressStream(resp, pbar)
            with tarfile.open(fileobj=stream, mode="r|gz") as tar:
                tar.extractall(path=root)


def fast_download_librispeech(data_root: str, subset: str = "train-clean-360") -> None:
    root = Path(data_root)
    subset_dir = root / "LibriSpeech" / subset
    if has_audio_files(str(subset_dir)) or has_audio_files(data_root):
        return
    root.mkdir(parents=True, exist_ok=True)

    _ensure_cli_tools(("aria2c", "pigz"))
    if shutil.which("aria2c") is None or shutil.which("pigz") is None:
        download_librispeech(data_root, subset)
        return

    archive_name = f"{subset}.tar.gz"
    archive_path = root / archive_name
    urls = [
        f"{OPENSLR_BASE_URL}/{archive_name}",
        f"{ELDA_BASE_URL}/{archive_name}",
    ]
    subprocess.run(
        [
            "aria2c",
            "-x", "16",
            "-s", "16",
            "-k", "4M",
            "--file-allocation=none",
            "--continue=true",
            "--summary-interval=10",
            "-d", str(root),
            "-o", archive_name,
            *urls,
        ],
        check=True,
    )
    subprocess.run(
        ["tar", "-I", "pigz", "-xf", str(archive_path), "-C", str(root)],
        check=True,
    )
    if archive_path.exists():
        os.remove(archive_path)


def discover_audio_files(data_root: str, subset: str = "") -> List[str]:
    root = Path(data_root)
    if subset and (root / "LibriSpeech" / subset).exists():
        root = root / "LibriSpeech" / subset
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")
    files = sorted(str(p) for p in root.rglob("*.flac"))
    if not files:
        raise FileNotFoundError(f"No .flac files found under: {root}")
    return files


def split_files(files: List[str], val_size: int, seed: int) -> Tuple[List[str], List[str]]:
    val_count = max(10, val_size)
    if len(files) <= val_count:
        raise ValueError(f"Found {len(files)} files, need more than {val_count} for train/val split")
    indices = list(range(len(files)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_idx = set(indices[:val_count])
    val_files = [files[i] for i in indices[:val_count]]
    train_files = [files[i] for i in range(len(files)) if i not in val_idx]
    return train_files, val_files


def split_hifitts2_entries(
    entries: List[Dict],
    val_size: int,
    seed: int,
) -> Tuple[List[Dict], List[Dict]]:
    """Split HiFiTTS-2 utterances by chapter so validation chapters never leak into training."""
    by_chapter: Dict[str, List[Dict]] = {}
    for e in entries:
        by_chapter.setdefault(e["chapter_path"], []).append(e)
    chapters = sorted(by_chapter.keys())
    rng = random.Random(seed)
    rng.shuffle(chapters)

    val_count = max(10, val_size)
    val_entries: List[Dict] = []
    val_chapters = set()
    for ch in chapters:
        if len(val_entries) >= val_count:
            break
        val_chapters.add(ch)
        val_entries.extend(by_chapter[ch])

    if len(val_chapters) >= len(chapters):
        # Fallback for tiny synthetic smoke tests with 1 chapter
        flat = list(entries)
        rng.shuffle(flat)
        split_at = min(max(1, val_size), max(1, len(flat) - 1))
        return flat[split_at:], flat[:split_at]

    train_entries = [e for ch in chapters if ch not in val_chapters for e in by_chapter[ch]]
    return train_entries, val_entries[: max(val_count, len(val_entries))]


def load_waveform_crop(
    path: str,
    target_sr: int,
    crop_samples: int,
    is_train: bool,
) -> torch.Tensor:
    if sf is not None:
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            total_frames = f.frames
            if sr == target_sr:
                needed = crop_samples
            else:
                needed = int(math.ceil(crop_samples * sr / target_sr)) + 16
            if total_frames > needed:
                if is_train:
                    start = torch.randint(0, total_frames - needed + 1, (1,)).item()
                else:
                    start = (total_frames - needed) // 2
                f.seek(start)
                data = f.read(needed, dtype="float32", always_2d=True)
            else:
                data = f.read(dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)
    else:
        wav, sr = torchaudio.load(path)
        wav = wav.float()
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav.squeeze(0)
    length = wav.size(0)
    if length > crop_samples:
        if is_train:
            start = torch.randint(0, length - crop_samples + 1, (1,)).item()
        else:
            start = (length - crop_samples) // 2
        wav = wav[start : start + crop_samples]
    elif length < crop_samples:
        wav = F.pad(wav, (0, crop_samples - length))
    return wav


def load_chapter_segment_crop(
    chapter_path: str,
    offset_sec: float,
    duration_sec: float,
    span_start_sec: float,
    span_end_sec: float,
    target_sr: int,
    crop_samples: int,
    is_train: bool,
) -> torch.Tensor:
    """Fast O(1)-seek crop directly inside a pre-transcoded HiFiTTS-2 chapter FLAC."""
    crop_sec = float(crop_samples) / float(target_sr)
    if duration_sec >= crop_sec:
        if is_train:
            seg_start = offset_sec + random.random() * (duration_sec - crop_sec)
        else:
            seg_start = offset_sec + 0.5 * (duration_sec - crop_sec)
        seg_dur = crop_sec
    else:
        # Extend within the chapter's clean speech span to avoid unnecessary zero-padding
        max_start = max(span_start_sec, span_end_sec - crop_sec)
        jitter = random.random() * duration_sec if is_train else 0.0
        seg_start = min(max(offset_sec + jitter, span_start_sec), max_start)
        seg_dur = min(crop_sec, max(0.0, span_end_sec - seg_start))

    if sf is not None:
        with sf.SoundFile(chapter_path) as f:
            sr = f.samplerate
            total_frames = f.frames
            start_frame = min(max(0, int(round(seg_start * sr))), max(0, total_frames - 1))
            needed = (
                crop_samples
                if sr == target_sr
                else int(math.ceil(crop_samples * sr / target_sr)) + 16
            )
            max_avail = max(0, total_frames - start_frame)
            read_frames = min(needed, max_avail, max(1, int(math.ceil(seg_dur * sr)) + 16))
            f.seek(start_frame)
            data = f.read(read_frames, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)
    else:
        wav, sr = torchaudio.load(chapter_path)
        wav = wav.float()
        start_frame = int(round(seg_start * sr))
        end_frame = int(round((seg_start + seg_dur) * sr))
        wav = wav[:, start_frame:end_frame]

    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav.squeeze(0)
    length = wav.size(0)
    if length > crop_samples:
        wav = wav[:crop_samples]
    elif length < crop_samples:
        wav = F.pad(wav, (0, crop_samples - length))
    return wav


class LibriSpeechCropDataset(Dataset):
    def __init__(
        self,
        files: List[str],
        sample_rate: int = 16000,
        crop_samples: int = 128000,
        is_train: bool = True,
    ):
        self.files = files
        self.sample_rate = sample_rate
        self.crop_samples = crop_samples
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        wav = load_waveform_crop(
            self.files[idx],
            self.sample_rate,
            self.crop_samples,
            self.is_train,
        )
        peak = wav.abs().max()
        if peak > 1e-6:
            wav = wav / peak
        return wav.unsqueeze(0)


class HiFiTTS2CropDataset(Dataset):
    """High-throughput seekable chapter dataset for nvidia/hifitts-2."""

    def __init__(
        self,
        entries: List[Dict],
        sample_rate: int = 16000,
        crop_samples: int = 128000,
        is_train: bool = True,
    ):
        # Store compact parallel tuples to avoid Python dict refcount CoW bloat across workers
        self.paths: List[str] = [e["chapter_path"] for e in entries]
        self.offsets: List[float] = [float(e["offset"]) for e in entries]
        self.durations: List[float] = [float(e["duration"]) for e in entries]
        self.span_starts: List[float] = [float(e.get("span_start", e["offset"])) for e in entries]
        self.span_ends: List[float] = [
            float(e.get("span_end", float(e["offset"]) + float(e["duration"]))) for e in entries
        ]
        self.sample_rate = sample_rate
        self.crop_samples = crop_samples
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        wav = load_chapter_segment_crop(
            chapter_path=self.paths[idx],
            offset_sec=self.offsets[idx],
            duration_sec=self.durations[idx],
            span_start_sec=self.span_starts[idx],
            span_end_sec=self.span_ends[idx],
            target_sr=self.sample_rate,
            crop_samples=self.crop_samples,
            is_train=self.is_train,
        )
        peak = wav.abs().max()
        if peak > 1e-6:
            wav = wav / peak
        return wav.unsqueeze(0)


def _find_hifitts2_manifest(cfg) -> Path:
    root = Path(cfg.data_root)
    expected = root / f"manifest_{cfg.hifitts2_subset}_{int(round(cfg.target_hours))}h_{cfg.sample_rate}hz.jsonl"
    if expected.exists():
        return expected
    candidates = list(root.glob("manifest_*.jsonl"))
    if candidates:
        # Prefer the largest manifest (avoids alphabetical sort picking '5h' over '200h')
        candidates.sort(key=lambda p: (p.stat().st_size, p.name))
        return candidates[-1]
    raise FileNotFoundError(
        f"No HiFiTTS-2 manifest found in {root}. Run with --download to prepare {cfg.target_hours}h."
    )


def create_dataloaders(
    cfg,
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, Optional[DistributedSampler], Dataset]:
    dataset_name = getattr(cfg, "dataset", "hifitts2").lower()

    if dataset_name in ("hifitts2", "hifitts-2", "nvidia/hifitts-2"):
        if cfg.download:
            if rank == 0:
                fast_download_hifitts2(
                    data_root=cfg.data_root,
                    subset=cfg.hifitts2_subset,
                    target_hours=cfg.target_hours,
                    sample_rate=cfg.sample_rate,
                    seed=cfg.split_seed,
                    download_workers=cfg.download_workers,
                )
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                dist.barrier()
        manifest_path = _find_hifitts2_manifest(cfg)
        entries, total_sec = _read_ready_manifest(manifest_path)
        if not entries:
            raise RuntimeError(f"HiFiTTS-2 manifest is empty: {manifest_path}")
        train_entries, val_entries = split_hifitts2_entries(entries, cfg.val_size, cfg.split_seed)
        train_ds: Dataset = HiFiTTS2CropDataset(
            entries=train_entries,
            sample_rate=cfg.sample_rate,
            crop_samples=cfg.crop_samples,
            is_train=True,
        )
        val_ds: Dataset = HiFiTTS2CropDataset(
            entries=val_entries,
            sample_rate=cfg.sample_rate,
            crop_samples=cfg.crop_samples,
            is_train=False,
        )
        if rank == 0:
            print(
                f"[HiFiTTS-2] Loaded {len(train_entries):,} train / {len(val_entries):,} val utterances "
                f"({total_sec / 3600.0:.2f}h total) from {manifest_path.name}",
                flush=True,
            )
    else:
        if cfg.download:
            if rank == 0:
                fast_download_librispeech(cfg.data_root, cfg.subset)
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                dist.barrier()
        all_files = discover_audio_files(cfg.data_root, cfg.subset)
        train_files, val_files = split_files(all_files, cfg.val_size, cfg.split_seed)
        train_ds = LibriSpeechCropDataset(
            files=train_files,
            sample_rate=cfg.sample_rate,
            crop_samples=cfg.crop_samples,
            is_train=True,
        )
        val_ds = LibriSpeechCropDataset(
            files=val_files,
            sample_rate=cfg.sample_rate,
            crop_samples=cfg.crop_samples,
            is_train=False,
        )

    train_sampler = (
        DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
        )
        if world_size > 1
        else None
    )
    loader_kwargs = {}
    if cfg.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(cfg.num_workers > 0),
        **loader_kwargs,
    )
    return train_loader, train_sampler, val_ds


def get_fixed_val_batch(val_ds: Dataset, num_samples: int) -> torch.Tensor:
    count = min(num_samples, len(val_ds))
    return torch.stack([val_ds[i] for i in range(count)], dim=0)


def load_librispeech_transcripts(files: List[str]) -> Dict[str, str]:
    """Load LibriSpeech *.trans.txt transcripts keyed by utterance stem (e.g. '19-198-0000')."""
    transcripts: Dict[str, str] = {}
    seen_dirs = set()
    for fpath in files:
        parent = Path(fpath).parent
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)
        for trans_file in parent.glob("*.trans.txt"):
            try:
                with open(trans_file, "r", encoding="utf-8") as tf:
                    for line in tf:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(maxsplit=1)
                        if len(parts) == 2:
                            transcripts[parts[0]] = parts[1].strip()
            except OSError:
                continue
    return transcripts


def attach_hifitts2_transcripts(
    entries: List[Dict],
    data_root: str,
    subset: str = "22khz",
    download: bool = False,
) -> List[Dict]:
    """Attach ground-truth text transcripts to HiFiTTS-2 manifest entries.

    Joins entries against nvidia/hifitts-2's utterance manifest (`manifest_{subset}.json`)
    via `audio_filepath`. If an older manifest lacks `audio_filepath`, it first recovers
    `audio_filepath` from `chapters_{subset}.json` using `(chapter_rel, offset)`.
    """
    if not entries:
        return []
    if all(bool(str(e.get("text", "")).strip()) for e in entries):
        return entries

    root = Path(data_root)
    needed_fps = {str(e["audio_filepath"]) for e in entries if e.get("audio_filepath")}

    # Backfill audio_filepath for manifests generated before audio_filepath was recorded
    missing_fp_entries = [e for e in entries if not e.get("audio_filepath") and not str(e.get("text", "")).strip()]
    if missing_fp_entries:
        chapters_json = root / f"chapters_{subset}.json"
        if not chapters_json.exists() and download:
            hf_ch_url = f"{HIFITTS2_HF_BASE}/{subset}/chapters_{subset}.json"
            print(f"[HiFiTTS-2] Downloading chapter metadata from {hf_ch_url} ...", flush=True)
            _download_file_fast(hf_ch_url, chapters_json)
        if chapters_json.exists():
            needed_chapters = {str(e.get("chapter_rel", "")) for e in missing_fp_entries if e.get("chapter_rel")}
            lookup_fp: Dict[Tuple[str, int], str] = {}
            with open(chapters_json, "r", encoding="utf-8") as cf:
                for raw in cf:
                    if not raw.strip():
                        continue
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    rel = str(rec.get("chapter_filepath", ""))
                    if rel not in needed_chapters:
                        continue
                    for u in rec.get("utterances", []):
                        afp = str(u.get("audio_filepath", ""))
                        if afp:
                            key = (rel, int(round(float(u.get("offset", 0.0)) * 100)))
                            lookup_fp[key] = afp
            for e in missing_fp_entries:
                key = (str(e.get("chapter_rel", "")), int(round(float(e.get("offset", 0.0)) * 100)))
                afp = lookup_fp.get(key)
                if afp:
                    e["audio_filepath"] = afp
                    needed_fps.add(afp)

    if not needed_fps:
        return [e for e in entries if str(e.get("text", "")).strip()]

    utt_manifest = root / f"manifest_{subset}.json"
    if not utt_manifest.exists():
        if download:
            hf_url = f"{HIFITTS2_HF_BASE}/{subset}/manifest_{subset}.json"
            print(f"[HiFiTTS-2] Downloading utterance transcripts from {hf_url} ...", flush=True)
            _download_file_fast(hf_url, utt_manifest)
        else:
            raise FileNotFoundError(
                f"HiFiTTS-2 transcript manifest not found at {utt_manifest}. "
                f"Pass --download_transcripts (or download {HIFITTS2_HF_BASE}/{subset}/manifest_{subset}.json)."
            )

    fp_to_text: Dict[str, str] = {}
    with open(utt_manifest, "r", encoding="utf-8") as mf:
        for raw in mf:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            afp = str(rec.get("audio_filepath", ""))
            if afp in needed_fps:
                txt = str(rec.get("normalized_text") or rec.get("text") or "").strip()
                if txt:
                    fp_to_text[afp] = txt
                if len(fp_to_text) == len(needed_fps):
                    break

    enriched: List[Dict] = []
    for e in entries:
        txt = str(e.get("text", "")).strip()
        if not txt:
            afp = str(e.get("audio_filepath", ""))
            txt = fp_to_text.get(afp, "")
        if txt:
            item = dict(e)
            item["text"] = txt
            enriched.append(item)
    return enriched


def load_utterance_waveform(
    path: str,
    target_sr: int,
    offset_sec: Optional[float] = None,
    duration_sec: Optional[float] = None,
    max_samples: Optional[int] = None,
) -> torch.Tensor:
    """Load an exact utterance waveform (full file or chapter slice) at target_sr, peak-normalized."""
    if sf is not None:
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            total_frames = f.frames
            if offset_sec is not None:
                start_frame = min(max(0, int(round(offset_sec * sr))), max(0, total_frames - 1))
                f.seek(start_frame)
            else:
                start_frame = 0
            max_avail = max(0, total_frames - start_frame)
            if duration_sec is not None:
                read_frames = min(max_avail, max(1, int(round(duration_sec * sr))))
            elif max_samples is not None:
                read_frames = min(
                    max_avail,
                    max_samples if sr == target_sr else int(math.ceil(max_samples * sr / target_sr)) + 16,
                )
            else:
                read_frames = max_avail
            data = f.read(read_frames, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T)
    else:
        wav, sr = torchaudio.load(path)
        wav = wav.float()
        if offset_sec is not None:
            start_frame = int(round(offset_sec * sr))
            end_frame = (
                int(round((offset_sec + duration_sec) * sr))
                if duration_sec is not None
                else wav.size(-1)
            )
            wav = wav[:, start_frame:end_frame]

    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    wav = wav.squeeze(0)
    if max_samples is not None and wav.size(0) > max_samples:
        wav = wav[:max_samples]
    peak = wav.abs().max()
    if peak > 1e-6:
        wav = wav / peak
    return wav


class LibriSpeechASRDataset(Dataset):
    """Full-utterance (waveform, transcript) dataset for LibriSpeech."""

    def __init__(
        self,
        files: List[str],
        sample_rate: int = 16000,
        min_audio_sec: float = 0.5,
        max_audio_sec: float = 20.0,
    ):
        transcripts = load_librispeech_transcripts(files)
        self.items: List[Tuple[str, str]] = []
        for fpath in files:
            stem = Path(fpath).stem
            txt = transcripts.get(stem, "").strip()
            if not txt:
                continue
            dur = _get_flac_duration(Path(fpath))
            if dur is not None and (dur < min_audio_sec or dur > max_audio_sec):
                continue
            self.items.append((fpath, txt))
        self.sample_rate = sample_rate
        self.max_samples = int(round(max_audio_sec * sample_rate))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        path, text = self.items[idx]
        wav = load_utterance_waveform(
            path=path,
            target_sr=self.sample_rate,
            max_samples=self.max_samples,
        )
        return wav.unsqueeze(0), text


class HiFiTTS2ASRDataset(Dataset):
    """Utterance-level (waveform, transcript) dataset for HiFiTTS-2."""

    def __init__(
        self,
        entries: List[Dict],
        sample_rate: int = 16000,
        min_audio_sec: float = 0.5,
        max_audio_sec: float = 20.0,
    ):
        filtered = [
            e
            for e in entries
            if str(e.get("text", "")).strip()
            and min_audio_sec <= float(e.get("duration", 0.0)) <= max_audio_sec
        ]
        self.paths: List[str] = [str(e["chapter_path"]) for e in filtered]
        self.offsets: List[float] = [float(e["offset"]) for e in filtered]
        self.durations: List[float] = [float(e["duration"]) for e in filtered]
        self.texts: List[str] = [str(e["text"]).strip() for e in filtered]
        self.sample_rate = sample_rate
        self.max_samples = int(round(max_audio_sec * sample_rate))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        wav = load_utterance_waveform(
            path=self.paths[idx],
            target_sr=self.sample_rate,
            offset_sec=self.offsets[idx],
            duration_sec=self.durations[idx],
            max_samples=self.max_samples,
        )
        return wav.unsqueeze(0), self.texts[idx]


def create_asr_datasets(
    dataset: str,
    data_root: str,
    subset: str = "train-clean-360",
    hifitts2_subset: str = "22khz",
    target_hours: float = 1500.0,
    sample_rate: int = 16000,
    val_size: int = 16,
    split_seed: int = 42,
    min_audio_sec: float = 0.5,
    max_audio_sec: float = 20.0,
    download_transcripts: bool = False,
) -> Tuple[Dataset, Dataset]:
    """Create utterance-level (audio, text) train/val datasets aligned with world-model splits."""
    ds_name = dataset.lower()
    if ds_name in ("hifitts2", "hifitts-2", "nvidia/hifitts-2"):
        class _MiniCfg:
            pass

        mini = _MiniCfg()
        mini.data_root = data_root
        mini.hifitts2_subset = hifitts2_subset
        mini.target_hours = target_hours
        mini.sample_rate = sample_rate
        manifest_path = _find_hifitts2_manifest(mini)
        entries, total_sec = _read_ready_manifest(manifest_path)
        if not entries:
            raise RuntimeError(f"HiFiTTS-2 manifest is empty: {manifest_path}")
        print(
            f"[ASR Data] Using HiFiTTS-2 manifest: {manifest_path.name} "
            f"({len(entries):,} raw utterances, {total_sec / 3600.0:.2f}h)",
            flush=True,
        )
        train_entries, val_entries = split_hifitts2_entries(entries, val_size, split_seed)
        train_entries = attach_hifitts2_transcripts(
            train_entries, data_root=data_root, subset=hifitts2_subset, download=download_transcripts
        )
        val_entries = attach_hifitts2_transcripts(
            val_entries, data_root=data_root, subset=hifitts2_subset, download=download_transcripts
        )
        train_ds: Dataset = HiFiTTS2ASRDataset(
            entries=train_entries,
            sample_rate=sample_rate,
            min_audio_sec=min_audio_sec,
            max_audio_sec=max_audio_sec,
        )
        val_ds: Dataset = HiFiTTS2ASRDataset(
            entries=val_entries,
            sample_rate=sample_rate,
            min_audio_sec=min_audio_sec,
            max_audio_sec=max_audio_sec,
        )
        return train_ds, val_ds

    all_files = discover_audio_files(data_root, subset)
    train_files, val_files = split_files(all_files, val_size, split_seed)
    train_ds = LibriSpeechASRDataset(
        files=train_files,
        sample_rate=sample_rate,
        min_audio_sec=min_audio_sec,
        max_audio_sec=max_audio_sec,
    )
    val_ds = LibriSpeechASRDataset(
        files=val_files,
        sample_rate=sample_rate,
        min_audio_sec=min_audio_sec,
        max_audio_sec=max_audio_sec,
    )
    return train_ds, val_ds
