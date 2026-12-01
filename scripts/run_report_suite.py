"""Automated Test, Boundary-Value, Fault-Injection & Performance Suite for A.R.G.U.S. Report.

Generates real, reproducible metrics and Markdown tables in docs/REPORT_TEST_RESULTS.md
covering Levels 1-3 (Unit, Integration, API, BVA, Fault Injection, and Latency Benchmarks).
"""

from __future__ import annotations

import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
import wave
from dataclasses import replace

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "RaspberryPiBackend"
AI_DIR = ROOT_DIR / "AI_Assistance_for_ARGUS"
OUT_PATH = ROOT_DIR / "docs" / "REPORT_TEST_RESULTS.md"

for p in (ROOT_DIR, BACKEND_DIR, AI_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _stats_ms(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    p95_idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return {
        "n": float(len(ordered)),
        "min": round(ordered[0], 2),
        "mean": round(statistics.mean(ordered), 2),
        "p95": round(ordered[p95_idx], 2),
        "max": round(ordered[-1], 2),
    }


def run_pytest_suite() -> tuple[int, int, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-q"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    output = proc.stdout + "\n" + proc.stderr
    m = re.search(r"(\d+)\s+passed", output)
    passed = int(m.group(1)) if m else 0
    m_fail = re.search(r"(\d+)\s+failed", output)
    failed = int(m_fail.group(1)) if m_fail else (0 if proc.returncode == 0 else 1)
    return passed, failed, elapsed


def run_extension_typecheck() -> tuple[bool, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["npm", "--prefix", "Voice Agent", "run", "typecheck"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        shell=(os.name == "nt"),
        check=False,
    )
    return proc.returncode == 0, round(time.perf_counter() - t0, 2)


def run_bva_and_api_fault_injection() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, dict[str, float]]]:
    os.environ["ARGUS_PIPECAT_ENABLED"] = "0"
    from fastapi.testclient import TestClient
    from app import main as app_main
    from app.core.config import settings
    from app.routers import voice as voice_router

    app_main.settings = replace(settings, wake_word_enabled=False, tts_enabled=False)

    bva_rows: list[dict[str, str]] = []
    fault_rows: list[dict[str, str]] = []
    latencies: dict[str, list[float]] = {
        "GET /health": [],
        "POST /distance": [],
        "WS /voice/ws round-trip": [],
    }

    with TestClient(app_main.app) as client:
        # 1. Boundary-Value Analysis around obstacle_distance_cm (default 80 cm) and 30 cm critical zone
        threshold = settings.obstacle_distance_cm
        for dist in (29.0, 30.0, 31.0, 79.0, 80.0, 81.0, 120.0):
            t0 = time.perf_counter()
            resp = client.post("/distance", json={"distance": dist})
            latencies["POST /distance"].append((time.perf_counter() - t0) * 1000.0)
            data = resp.json()
            expected_obs = dist <= threshold
            passed = resp.status_code == 200 and data["obstacle_detected"] == expected_obs
            bva_rows.append(
                {
                    "distance_cm": f"{dist:.0f}",
                    "expected_obstacle": str(expected_obs),
                    "actual_obstacle": str(data.get("obstacle_detected")),
                    "status": "PASS" if passed else "FAIL",
                }
            )

        # Repeated /health trials
        for _ in range(10):
            t0 = time.perf_counter()
            r = client.get("/health")
            latencies["GET /health"].append((time.perf_counter() - t0) * 1000.0)
            assert r.status_code == 200

        # Repeated /voice/ws round-trip trials
        for i in range(5):
            voice_router.tasks.clear()
            voice_router.pending_queue.clear()
            with client.websocket_connect("/voice/ws") as ws:
                t0 = time.perf_counter()
                cmd_resp = client.post("/voice/command", json={"command": f"open YouTube #{i}"})
                tid = cmd_resp.json()["task_id"]
                pushed = ws.receive_json()
                assert pushed["task"]["task_id"] == tid
                ws.send_json({"type": "result", "task_id": tid, "ok": True, "result": "Done."})
                latencies["WS /voice/ws round-trip"].append((time.perf_counter() - t0) * 1000.0)

        # 2. Fault Injection: malformed /distance payload
        r_bad_dist = client.post("/distance", json={"wrong_field": 50})
        fault_rows.append(
            {
                "fault": "Malformed /distance JSON payload",
                "expected": "HTTP 422 Validation Error",
                "observed": f"HTTP {r_bad_dist.status_code}",
                "status": "PASS" if r_bad_dist.status_code == 422 else "FAIL",
            }
        )

        # 3. Fault Injection: invalid task_id lookup
        r_missing_task = client.get("/voice/status/nonexistent-id")
        fault_rows.append(
            {
                "fault": "Unknown task_id on /voice/status/{id}",
                "expected": "HTTP 404 Task ID not found",
                "observed": f"HTTP {r_missing_task.status_code}",
                "status": "PASS" if r_missing_task.status_code == 404 else "FAIL",
            }
        )

        # 4. Fault Injection: empty audio on /voice/transcribe
        r_empty_audio = client.post("/voice/transcribe", content=b"")
        fault_rows.append(
            {
                "fault": "Empty audio body on /voice/transcribe",
                "expected": "HTTP 400 Empty audio payload",
                "observed": f"HTTP {r_empty_audio.status_code}",
                "status": "PASS" if r_empty_audio.status_code == 400 else "FAIL",
            }
        )

        # 5. Fault Injection: offline AssistantEngine / missing camera fallback
        import assistant as ai_assistant_mod
        from memory import MemoryManager

        eng = ai_assistant_mod.AssistantEngine(vision=None, memory=MemoryManager())
        resp_text, intent, *_ = eng.process("read the text in front of me")
        fault_rows.append(
            {
                "fault": "Camera / Vision module disconnected (vision=None)",
                "expected": "Graceful spoken offline message (no exception)",
                "observed": f"intent={intent}, msg='{resp_text[:55]}...'",
                "status": "PASS" if isinstance(resp_text, str) and len(resp_text) > 5 else "FAIL",
            }
        )

    return bva_rows, fault_rows, {k: _stats_ms(v) for k, v in latencies.items()}


def run_audio_benchmarks() -> dict[str, dict[str, float]]:
    import io
    import config as ai_config
    from wake_kws import SherpaWakeDetector

    results: dict[str, dict[str, float]] = {}

    # 1. sherpa-onnx KWS inference latency on local positive/negative WAVs
    pos_wav = AI_DIR / "models" / ai_config.SHERPA_KWS_MODEL_NAME / "test_wavs" / "0.wav"
    if pos_wav.exists():
        detector = SherpaWakeDetector()
        with wave.open(str(pos_wav), "rb") as wf:
            pcm = wf.readframes(wf.getnframes())
        kws_times: list[float] = []
        for _ in range(5):
            detector.reset()
            t0 = time.perf_counter()
            detector.process_pcm16(pcm, run_vad=False)
            kws_times.append((time.perf_counter() - t0) * 1000.0)
        results["sherpa-onnx KWS (full WAV decode)"] = _stats_ms(kws_times)

    # 2. Piper local neural TTS synthesis latency
    onnx_path = pathlib.Path(ai_config.PIPER_MODEL_DIR) / f"{ai_config.PIPER_VOICE_MODEL}.onnx"
    if onnx_path.exists():
        from piper import PiperVoice

        voice = PiperVoice.load(str(onnx_path))
        tts_times: list[float] = []
        for phrase in (
            "Hey Sudhanshu, how may I help you?",
            "Yes Sudhanshu, I'm listening.",
            "Careful, obstacle 45 centimeters ahead.",
            "Playing your song on YouTube.",
            "Right here, Sudhanshu. What's up?",
        ):
            t0 = time.perf_counter()
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                voice.synthesize_wav(phrase, wf)
            tts_times.append((time.perf_counter() - t0) * 1000.0)
        results["Piper ONNX TTS (local synthesis)"] = _stats_ms(tts_times)

    return results


def main() -> None:
    passed, failed, pytest_secs = run_pytest_suite()
    ts_ok, ts_secs = run_extension_typecheck()
    bva_rows, fault_rows, api_stats = run_bva_and_api_fault_injection()
    audio_stats = run_audio_benchmarks()
    all_stats = {**audio_stats, **api_stats}

    lines: list[str] = [
        "# A.R.G.U.S. Automated Test & Benchmark Results",
        "",
        "Generated automatically from `scripts/run_report_suite.py`.",
        "",
        "## 1. Unit & Integration Test Summary (Levels 1 & 2)",
        "",
        "| Suite | Result | Cases | Duration |",
        "|---|---|---|---|",
        f"| Python Backend, KWS, Pipecat & Bridge (`pytest tests/`) | {'PASS' if failed == 0 else 'FAIL'} | {passed} passed, {failed} failed | {pytest_secs:.2f}s |",
        f"| Chrome MV3 Extension TypeScript (`tsc --noEmit`) | {'PASS' if ts_ok else 'FAIL'} | Full typecheck | {ts_secs:.2f}s |",
        "",
        "## 2. Boundary-Value Analysis — LiDAR / Distance Threshold (`80 cm` Backend Alert)",
        "",
        "| Distance (cm) | Expected Obstacle Alert | Observed `obstacle_detected` | Status |",
        "|---|---|---|---|",
    ]
    for r in bva_rows:
        lines.append(f"| {r['distance_cm']} | {r['expected_obstacle']} | {r['actual_obstacle']} | {r['status']} |")

    lines.extend(
        [
            "",
            "## 3. Fault-Injection & Negative API Tests",
            "",
            "| Fault Scenario | Expected Behavior | Observed | Status |",
            "|---|---|---|---|",
        ]
    )
    for r in fault_rows:
        lines.append(f"| {r['fault']} | {r['expected']} | {r['observed']} | {r['status']} |")

    lines.extend(
        [
            "",
            "## 4. Measured Component Latency (Repeated Trials)",
            "",
            "| Component / Endpoint | Trials ($N$) | Min (ms) | Mean (ms) | P95 (ms) | Max (ms) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for name, s in all_stats.items():
        lines.append(f"| {name} | {int(s['n'])} | {s['min']} | {s['mean']} | {s['p95']} | {s['max']} |")

    lines.extend(
        [
            "",
            "## 5. Hardware & Level 4 Checklist (Measure on Physical Pi + Participants)",
            "",
            "- [ ] Physical VL53L0X LiDAR ruler test at **29 cm, 31 cm, 79 cm, 81 cm**",
            "- [ ] Raspberry Pi 4 cold-boot timing until `GET /health` reports `\"pipecat_active\": true`",
            "- [ ] Level 4 Acceptance Trials with participants (record participant count, role, task completion %, and 1–5 ratings)",
        ]
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote {OUT_PATH}")
    print(f"pytest: {passed} passed, {failed} failed ({pytest_secs:.2f}s) | typecheck: {ts_ok} ({ts_secs:.2f}s)")


if __name__ == "__main__":
    main()
