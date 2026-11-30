"""
ARGUS Vision Module
Captures frames and performs AI-powered scene understanding
using the Llama 3.2 Vision API (NVIDIA NIM, OpenAI-compatible).

Supports two capture sources (auto-detected):
  1. ESP32-CAM over HTTP  — used on Raspberry Pi (no OpenCV needed)
  2. Local USB webcam      — used on laptop for demo/debugging

Cross-platform: Windows (DirectShow), Linux/Pi (V4L2), macOS (AVFoundation).
"""

import base64
import io
import ipaddress
import re
import socket
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from typing import Optional, Tuple
from openai import OpenAI

# ── Optional imports (graceful degradation) ──────────
try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import requests as _requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    import serial as _serial
    import serial.tools.list_ports as _serial_list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    _serial = None
    _serial_list_ports = None
    SERIAL_AVAILABLE = False

SERIAL_CAM_MAGIC = b"AGJP"
SERIAL_CAM_BAUD = 460800


def _read_exact(ser, size: int, deadline: float) -> bytes:
    """Read exact `size` bytes from a pyserial-like stream before `deadline`."""
    buf = bytearray()
    while len(buf) < size:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out reading {size} bytes from USB serial camera")
        chunk = ser.read(size - len(buf))
        if chunk:
            buf.extend(chunk)
        else:
            time.sleep(0.005)
    return bytes(buf)


def _read_serial_jpeg_frame(ser, timeout_s: float = 3.0) -> bytes:
    """Request one JPEG frame over USB Serial (`CAPTURE\\n` -> `AGJP` + uint32 len + JPEG)."""
    if hasattr(ser, "reset_input_buffer"):
        ser.reset_input_buffer()
    ser.write(b"CAPTURE\n")
    if hasattr(ser, "flush"):
        ser.flush()

    deadline = time.monotonic() + timeout_s
    window = bytearray()
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for AGJP frame header from ESP32-CAM")
        byte = ser.read(1)
        if not byte:
            time.sleep(0.005)
            continue
        window.extend(byte)
        if len(window) > 4:
            del window[:-4]
        if bytes(window) == SERIAL_CAM_MAGIC:
            break

    len_bytes = _read_exact(ser, 4, deadline)
    (jpeg_len,) = struct.unpack("<I", len_bytes)
    if jpeg_len < 100 or jpeg_len > 2_000_000:
        raise ValueError(f"Invalid JPEG length from ESP32-CAM serial: {jpeg_len}")
    return _read_exact(ser, jpeg_len, deadline)

# Import config
from config import (
    GROQ_API_KEY, GROQ_BASE_URL, GROQ_VISION_MODEL,
    KIMI_API_KEY, KIMI_VISION_MODEL, KIMI_BASE_URL, SCENE_PROMPT,
    CURRENCY_PROMPT, OCR_PROMPT, OBJECT_PROMPT,
    IMAGE_MAX_SIZE, ESP32_CAM_URL, ESP32_POLL_INTERVAL,
)


def _get_camera_backend():
    """Return the best OpenCV camera backend for the current platform."""
    if not CV2_AVAILABLE:
        return None
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    elif sys.platform == "linux":
        return cv2.CAP_V4L2
    elif sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


class VisionModule:
    """
    Handles zero-latency image capture and Llama 3.2 Vision scene description.
    Uses an asynchronous background frame buffer for instantaneous (0ms) frame access
    directly from the ESP32-CAM smart glasses hardware.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        esp32_url: str = ESP32_CAM_URL,
    ):
        if api_key is None:
            if GROQ_API_KEY:
                api_key = GROQ_API_KEY
                base_url = base_url or GROQ_BASE_URL
                model_name = model_name or GROQ_VISION_MODEL
            else:
                api_key = KIMI_API_KEY
                base_url = base_url or KIMI_BASE_URL
                model_name = model_name or KIMI_VISION_MODEL
        else:
            base_url = base_url or KIMI_BASE_URL
            model_name = model_name or KIMI_VISION_MODEL

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY or KIMI_API_KEY is not set. "
                "Please add it to your .env file."
            )
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model_name = model_name
        self.scene_prompt = SCENE_PROMPT
        raw_url = esp32_url.strip().rstrip("/") if esp32_url else ""
        self._configured_esp32_url = raw_url
        self._use_serial = raw_url.lower().startswith("serial")
        self._serial_port_hint = ""
        if self._use_serial and "://" in raw_url:
            self._serial_port_hint = raw_url.split("://", 1)[1].strip()
        self._serial_conn = None
        self._use_esp32 = bool(raw_url) and not self._use_serial
        self.esp32_url = "" if raw_url.lower() == "auto" else raw_url
        self._last_discovery_time = 0.0
        self._discovery_lock = threading.Lock()

        if self._use_serial and not SERIAL_AVAILABLE:
            raise ImportError(
                "The 'pyserial' library is required for USB serial ESP32-CAM mode. "
                "Install it with: pip install pyserial"
            )
        if self._use_esp32 and not REQUESTS_AVAILABLE:
            raise ImportError(
                "The 'requests' library is required for ESP32-CAM. "
                "Install it with: pip install requests"
            )
        
        # Configure a persistent HTTP session with keep-alive for faster ESP32 requests
        if REQUESTS_AVAILABLE:
            self.session = _requests.Session()
            adapter = _requests.adapters.HTTPAdapter(
                pool_connections=2,
                pool_maxsize=2,
                max_retries=0,
            )
            self.session.mount("http://", adapter)
        else:
            self.session = None

        # ── Async Background Frame Buffer (Zero-Latency) ──────
        self._latest_frame: Optional[Image.Image] = None
        self._last_frame_time: float = 0.0
        self._frame_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._bg_running = True
        self._bg_thread = None

        if self._use_esp32 or self._use_serial:
            self._bg_thread = threading.Thread(
                target=self._background_frame_fetcher,
                name="ESP32-FrameBuffer",
                daemon=True,
            )
            self._bg_thread.start()

    def _open_serial_port(self):
        """Open (or reuse) the USB Serial connection to ESP32-CAM."""
        if self._serial_conn is not None and getattr(self._serial_conn, "is_open", False):
            return self._serial_conn
        if not SERIAL_AVAILABLE or _serial is None:
            raise RuntimeError("pyserial is not installed.")

        candidates: list[str] = []
        if self._serial_port_hint:
            candidates.append(self._serial_port_hint)
        elif _serial_list_ports is not None:
            ports = list(_serial_list_ports.comports())
            ports.sort(
                key=lambda p: (
                    0 if any(k in (p.device + " " + (p.description or "")).lower() for k in ("ttyusb", "ttyacm", "ch340", "cp210", "usb")) else 1,
                    p.device,
                )
            )
            candidates.extend(p.device for p in ports)

        for port in candidates:
            for baud in (SERIAL_CAM_BAUD, 115200):
                try:
                    conn = _serial.Serial()
                    conn.port = port
                    conn.baudrate = baud
                    conn.timeout = 0.25
                    conn.dsrdtr = False
                    conn.rtscts = False
                    conn.open()
                    # Safe ESP32-CAM-MB order: release RTS (GPIO0=1) BEFORE DTR (EN=1)
                    conn.rts = False
                    conn.dtr = False
                    time.sleep(0.25)
                    conn.reset_input_buffer()
                    reply = b""
                    for attempt in range(3):
                        if attempt == 2 and not reply:
                            # Pulse clean hardware reset into normal flash boot (GPIO0=1, EN pulse)
                            conn.rts = False
                            conn.dtr = True
                            time.sleep(0.08)
                            conn.dtr = False
                            time.sleep(1.4)
                            conn.reset_input_buffer()
                        conn.write(b"PING\n")
                        conn.flush()
                        deadline = time.monotonic() + 0.6
                        while time.monotonic() < deadline:
                            line = conn.readline()
                            if line:
                                reply += line
                                if b"ARGUS_CAM_OK" in reply or b"ARGUS_USB_CAM_READY" in reply:
                                    break
                        if b"ARGUS_CAM_OK" in reply or b"ARGUS_USB_CAM_READY" in reply or b"ERR:CAMERA_INIT_FAILED" in reply:
                            break
                    if b"ERR:CAMERA_INIT_FAILED" in reply:
                        conn.close()
                        raise RuntimeError(
                            f"ESP32-CAM responded on {port}, but OV2640 camera init failed (check ribbon cable)."
                        )
                    if b"ARGUS_CAM_OK" in reply or b"ARGUS_USB_CAM_READY" in reply or self._serial_port_hint:
                        self._serial_conn = conn
                        print(f"    [Vision] Connected to ESP32-CAM over USB Serial at {port} ({baud} baud)")
                        return conn
                    print(f"    [Vision] Serial probe {port}@{baud} got unexpected reply: {reply!r}")
                    conn.close()
                except RuntimeError:
                    raise
                except Exception as exc:
                    print(f"    [Vision] Serial probe {port}@{baud} failed: {exc}")
                    continue

        raise RuntimeError(
            "Cannot connect to ESP32-CAM over USB Serial. Check USB cable and ESP32_CAM_URL=serial."
        )

    def capture_serial(self) -> Image.Image:
        """Capture one JPEG frame from ESP32-CAM over USB Serial."""
        with self._capture_lock:
            conn = self._open_serial_port()
            try:
                jpeg_bytes = _read_serial_jpeg_frame(conn, timeout_s=3.0)
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                self._serial_conn = None
                raise
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        with self._frame_lock:
            self._latest_frame = img
            self._last_frame_time = time.time()
        return img

    def _background_frame_fetcher(self) -> None:
        """Continuously cache latest frame from ESP32-CAM into RAM for 0ms access."""
        http_client = self.session if self.session else _requests
        consecutive_failures = 0

        while self._bg_running:
            if self._use_serial:
                try:
                    self.capture_serial()
                    consecutive_failures = 0
                    time.sleep(ESP32_POLL_INTERVAL)
                except Exception:
                    consecutive_failures += 1
                    time.sleep(1.0)
                continue

            if not self.esp32_url:
                self._refresh_esp32_url()
                if not self.esp32_url:
                    time.sleep(2.0)
                    continue

            capture_url = f"{self.esp32_url}/capture"
            try:
                with self._capture_lock:
                    resp = http_client.get(capture_url, timeout=(3.0, 8.0))
                if resp.status_code == 200 and len(resp.content) > 100:
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    with self._frame_lock:
                        self._latest_frame = img
                        self._last_frame_time = time.time()
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                time.sleep(ESP32_POLL_INTERVAL)
            except Exception:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    self._refresh_esp32_url()
                    consecutive_failures = 0
                time.sleep(1.0)

    # ── ESP32-CAM Auto-Discovery & Direct Capture ────────

    _ESP32_MAX_RETRIES = 2
    _ESP32_RETRY_DELAY = 0.5

    def _refresh_esp32_url(self, force: bool = False) -> str:
        """Resolve ESP32-CAM via mDNS (argus-cam.local) or /24 LAN scan, throttled."""
        with self._discovery_lock:
            now = time.time()
            if not force and (now - self._last_discovery_time) < 10.0:
                return self.esp32_url
            self._last_discovery_time = now

            preferred = "" if self._configured_esp32_url.lower() == "auto" else self._configured_esp32_url
            found = self.discover_esp32(preferred_url=preferred)
            if found:
                if found.startswith("http://argus-cam.local"):
                    try:
                        resolved_ip = socket.gethostbyname("argus-cam.local")
                        if resolved_ip:
                            found = f"http://{resolved_ip}"
                    except OSError:
                        pass
                if found != self.esp32_url:
                    print(f"    [Vision] Discovered ESP32-CAM at {found}")
                self.esp32_url = found
            return self.esp32_url

    def capture_esp32(self) -> Image.Image:
        """
        Fetch a single JPEG frame from the ESP32-CAM over HTTP.
        Returns a PIL Image directly.
        """
        # First check if RAM buffer has a fresh frame
        with self._frame_lock:
            if self._latest_frame is not None and (time.time() - self._last_frame_time) < 15.0:
                return self._latest_frame

        if not self.esp32_url:
            self._refresh_esp32_url(force=True)

        http_client = self.session if self.session else _requests

        for rediscover in (False, True):
            if rediscover:
                self._refresh_esp32_url(force=True)
            if not self.esp32_url:
                continue

            capture_url = f"{self.esp32_url}/capture"
            for attempt in range(1, self._ESP32_MAX_RETRIES + 1):
                try:
                    with self._capture_lock:
                        resp = http_client.get(capture_url, timeout=(3.0, 10.0))
                    resp.raise_for_status()
                    if len(resp.content) > 100:
                        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                        with self._frame_lock:
                            self._latest_frame = img
                            self._last_frame_time = time.time()
                        return img
                except (_requests.ConnectionError, _requests.Timeout, OSError):
                    if attempt < self._ESP32_MAX_RETRIES:
                        time.sleep(self._ESP32_RETRY_DELAY)
                except Exception as e:
                    raise RuntimeError(f"ESP32-CAM capture failed: {e}")

        raise RuntimeError(
            "Cannot connect to ESP32-CAM (tried mDNS argus-cam.local and LAN discovery). "
            "Please check that the glasses camera is powered on and connected to the same Wi-Fi."
        )

    @staticmethod
    def _get_local_ipv4() -> Optional[str]:
        """Return this machine's active LAN IPv4 address without sending network traffic."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            sock.close()
            return ip
        except Exception:
            try:
                ip = socket.gethostbyname(socket.gethostname())
                return None if ip.startswith("127.") else ip
            except Exception:
                return None

    @classmethod
    def discover_esp32(cls, preferred_url: str = "") -> Optional[str]:
        """Find ESP32-CAM via preferred URL, mDNS (argus-cam.local), or parallel /24 scan."""
        if not REQUESTS_AVAILABLE:
            return None

        candidates = []
        if preferred_url and preferred_url.lower() != "auto":
            candidates.append(preferred_url.rstrip("/"))
        if "http://argus-cam.local" not in candidates:
            candidates.append("http://argus-cam.local")

        for url in candidates:
            if cls.check_esp32(url):
                return url

        local_ip = cls._get_local_ipv4()
        if not local_ip:
            return None

        network = ipaddress.ip_network(f"{local_ip}/24", strict=False)
        hosts = [str(host) for host in network.hosts() if str(host) != local_ip]

        def _probe(ip: str) -> Optional[Tuple[int, str]]:
            url = f"http://{ip}"
            try:
                resp = _requests.get(f"{url}/capture", timeout=(0.35, 0.5))
                ctype = resp.headers.get("Content-Type", "")
                if resp.status_code == 200 and "image/jpeg" in ctype and len(resp.content) > 100:
                    priority = 0 if resp.headers.get("X-ARGUS-Device") == "esp32-cam" else 1
                    return (priority, url)
            except Exception:
                pass
            return None

        matches = []
        with ThreadPoolExecutor(max_workers=64) as pool:
            for hit in pool.map(_probe, hosts):
                if hit is not None:
                    matches.append(hit)

        if not matches:
            return None
        matches.sort(key=lambda item: item[0])
        return matches[0][1]

    @staticmethod
    def check_esp32(url: str) -> bool:
        """Check whether the ESP32-CAM is reachable."""
        if not REQUESTS_AVAILABLE or not url or url.lower() == "auto":
            return False
        capture_url = f"{url.rstrip('/')}/capture"
        try:
            resp = _requests.get(capture_url, timeout=(2.0, 3.0))
            if resp.status_code == 200 and len(resp.content) > 100:
                return True
        except Exception:
            pass
        return False

    # ── Local Webcam Capture ─────────────────────────────

    def capture_frame(self):
        """
        Capture a single frame from the default webcam.
        Returns the frame as a BGR numpy array.
        Raises RuntimeError if the webcam is unavailable.
        """
        if not CV2_AVAILABLE:
            raise RuntimeError(
                "OpenCV is not installed. On Raspberry Pi with ESP32-CAM, "
                "set ESP32_CAM_URL in config_pi.py instead."
            )
        cap = cv2.VideoCapture(0, _get_camera_backend())
        if not cap.isOpened():
            raise RuntimeError(
                "Webcam not available. Please check your camera connection."
            )
        try:
            # Fewer warm-up frames — faster on Pi hardware
            for _ in range(2):
                cap.read()
            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError("Failed to capture image from webcam.")
            return frame
        finally:
            cap.release()

    def frame_to_pil(self, frame) -> Image.Image:
        """Convert an OpenCV BGR frame or PIL Image to a PIL RGB Image."""
        if isinstance(frame, Image.Image):
            return frame.convert("RGB")
        if not CV2_AVAILABLE:
            raise RuntimeError("OpenCV is required for frame_to_pil.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def pil_to_bytes(self, pil_image: Image.Image) -> bytes:
        """Convert a PIL Image to JPEG bytes for the API, resizing if necessary."""
        pil_image.thumbnail(IMAGE_MAX_SIZE)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="JPEG", quality=75)
        return buffer.getvalue()

    @staticmethod
    def check_webcam() -> bool:
        """Check whether a local webcam is accessible."""
        if not CV2_AVAILABLE:
            return False
        try:
            cap = cv2.VideoCapture(0, _get_camera_backend())
            available = cap.isOpened()
            cap.release()
            return available
        except Exception:
            return False

    def check_camera(self) -> bool:
        """Check whether the configured camera source is available."""
        if self._use_serial:
            for _ in range(8):
                with self._frame_lock:
                    if self._latest_frame is not None:
                        return True
                time.sleep(0.15)
            try:
                self.capture_serial()
                return True
            except Exception:
                return False
        if self._use_esp32:
            # First check if the background RAM frame buffer has captured a frame
            for _ in range(12):
                with self._frame_lock:
                    if self._latest_frame is not None:
                        return True
                time.sleep(0.15)
            # If not yet populated in RAM, try direct check
            return self.check_esp32(self.esp32_url)
        return self.check_webcam()

    # ── Unified Capture (0ms Instant Frame Access) ───────────

    def _capture_pil(self, frame=None) -> Image.Image:
        """
        Capture an image as a PIL Image.
        Returns the instantaneous cached frame from the ESP32-CAM glasses hardware in 0ms,
        or performs direct capture if cache is empty.
        """
        if frame is not None:
            if isinstance(frame, Image.Image):
                return frame
            return self.frame_to_pil(frame)

        # For ESP32-CAM Smart Glasses hardware (USB Serial or Wi-Fi HTTP):
        if self._use_serial or self._use_esp32:
            with self._frame_lock:
                # If cached frame is available and less than 15s old, return instantly (0ms)
                if self._latest_frame is not None and (time.time() - self._last_frame_time) < 15.0:
                    return self._latest_frame

            if self._use_serial:
                return self.capture_serial()
            return self.capture_esp32()

        # Local webcam mode (when ESP32 is not configured)
        frame = self.capture_frame()
        return self.frame_to_pil(frame)

    # ── Scene Description ────────────────────────────────

    def describe_scene(
        self,
        frame=None,
        custom_prompt: Optional[str] = None,
    ) -> Tuple[str, Optional[Image.Image]]:
        """
        Capture (or use provided) frame, send to Llama 3.2 Vision,
        and return a natural-language scene description.

        Args:
            frame: Optional pre-captured BGR frame. If None, captures live.
            custom_prompt: Optional override for the default scene prompt.

        Returns:
            Tuple of (description_text, pil_image).
        """
        t0 = time.time()
        pil_image = self._capture_pil(frame)
        t_capture = time.time() - t0
        print(f"    [Vision] Image capture took {t_capture:.2f}s")

        t0 = time.time()
        image_bytes = self.pil_to_bytes(pil_image)
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        prompt = custom_prompt or self.scene_prompt
        t_encode = time.time() - t0
        print(f"    [Vision] Encoding & scaling took {t_encode:.2f}s")

        t0 = time.time()
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{b64_image}",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=150,
                temperature=0.35,
                timeout=12.0,
            )
            t_api = time.time() - t0
            print(f"    [Vision] Vision API ({self.model_name}) took {t_api:.2f}s")
            raw_text = response.choices[0].message.content or ""
            description = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
            if not description:
                description = "I captured an image but could not generate a description. Please try again."
                
        except Exception as e:
            print(f"[VisionModule] Vision API error: {e}")
            description = f"Error occurred: {str(e)}"

        return description, pil_image

    def describe_with_question(
        self, question: str, frame=None
    ) -> Tuple[str, Optional[Image.Image]]:
        """
        Answer a specific visual question about the scene.
        Augments the user's question with warm human-companion accessibility context.
        """
        augmented_prompt = (
            f"You are ARGUS, a warm, observant human companion speaking directly to a blind user wearing smart glasses. "
            f"They asked: \"{question}\"\n\n"
            f"Look closely at what's in front of them and answer naturally and kindly like a friend beside them. "
            f"Give clear left, right, or straight-ahead directions and mention any hazards first in 2 concise spoken sentences."
        )
        return self.describe_scene(frame=frame, custom_prompt=augmented_prompt)

    def detect_currency(
        self, question: str = "", frame=None
    ) -> Tuple[str, Optional[Image.Image]]:
        """Identify Indian currency notes and coins in the frame."""
        prompt = (
            f"{CURRENCY_PROMPT}\n\n"
            f"The user is asking: \"{question}\"\n"
            f"Identify the Indian rupee banknote or coin denomination held in the user's hand and state its value clearly."
        ) if question else CURRENCY_PROMPT
        return self.describe_scene(frame=frame, custom_prompt=prompt)

    def read_text_ocr(
        self, question: str = "", frame=None
    ) -> Tuple[str, Optional[Image.Image]]:
        """Read text, signs, labels, or documents in the frame (OCR)."""
        prompt = (
            f"{OCR_PROMPT}\n\n"
            f"User asked: \"{question}\"\n"
            f"Read and transcribe the key text visible in this image clearly."
        ) if question else OCR_PROMPT
        return self.describe_scene(frame=frame, custom_prompt=prompt)

    def detect_objects(
        self, question: str = "", frame=None
    ) -> Tuple[str, Optional[Image.Image]]:
        """Detect specific objects and report spatial locations (left, right, ahead)."""
        prompt = (
            f"{OBJECT_PROMPT}\n\n"
            f"User asked: \"{question}\"\n"
            f"List key objects and their relative locations."
        ) if question else OBJECT_PROMPT
        return self.describe_scene(frame=frame, custom_prompt=prompt)

