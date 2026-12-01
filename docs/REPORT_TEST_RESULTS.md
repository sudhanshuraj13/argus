# A.R.G.U.S. Automated Test & Benchmark Results

Generated automatically from `scripts/run_report_suite.py`.

## 1. Unit & Integration Test Summary (Levels 1 & 2)

| Suite | Result | Cases | Duration |
|---|---|---|---|
| Python Backend, KWS, Pipecat & Bridge (`pytest tests/`) | PASS | 17 passed, 0 failed | 20.39s |
| Chrome MV3 Extension TypeScript (`tsc --noEmit`) | PASS | Full typecheck | 2.43s |

## 2. Boundary-Value Analysis — LiDAR / Distance Threshold (`80 cm` Backend Alert)

| Distance (cm) | Expected Obstacle Alert | Observed `obstacle_detected` | Status |
|---|---|---|---|
| 29 | True | True | PASS |
| 30 | True | True | PASS |
| 31 | True | True | PASS |
| 79 | True | True | PASS |
| 80 | True | True | PASS |
| 81 | False | False | PASS |
| 120 | False | False | PASS |

## 3. Fault-Injection & Negative API Tests

| Fault Scenario | Expected Behavior | Observed | Status |
|---|---|---|---|
| Malformed /distance JSON payload | HTTP 422 Validation Error | HTTP 422 | PASS |
| Unknown task_id on /voice/status/{id} | HTTP 404 Task ID not found | HTTP 404 | PASS |
| Empty audio body on /voice/transcribe | HTTP 400 Empty audio payload | HTTP 400 | PASS |
| Camera / Vision module disconnected (vision=None) | Graceful spoken offline message (no exception) | intent=ocr, msg='Sorry, the camera system is not available right now....' | PASS |

## 4. Measured Component Latency (Repeated Trials)

| Component / Endpoint | Trials ($N$) | Min (ms) | Mean (ms) | P95 (ms) | Max (ms) |
|---|---|---|---|---|---|
| sherpa-onnx KWS (full WAV decode) | 5 | 195.4 | 212.88 | 220.96 | 220.96 |
| Piper ONNX TTS (local synthesis) | 5 | 110.59 | 142.27 | 175.84 | 175.84 |
| GET /health | 10 | 2.24 | 3.67 | 5.26 | 5.26 |
| POST /distance | 7 | 3.36 | 3569.64 | 7567.52 | 7567.52 |
| WS /voice/ws round-trip | 5 | 3.33 | 4.2 | 4.88 | 4.88 |

## 5. Hardware & Level 4 Checklist (Measure on Physical Pi + Participants)

- [ ] Physical VL53L0X LiDAR ruler test at **29 cm, 31 cm, 79 cm, 81 cm**
- [ ] Raspberry Pi 4 cold-boot timing until `GET /health` reports `"pipecat_active": true`
- [ ] Level 4 Acceptance Trials with participants (record participant count, role, task completion %, and 1–5 ratings)
