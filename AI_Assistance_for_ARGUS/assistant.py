"""
ARGUS Supervisor Agent Engine
Acts as the central Supervisor Agent routing user queries to specialized subagents:
  1. Vision Subagent       → ESP32-CAM + Llama 3.2 Vision (for scene/visual queries)
  2. Conversational Subagent → Llama 3.2 Text Instruct + Memory (for day-to-day chat, notes, time, date)
  3. Browser Subagent      → Voice-controlled Web Automation Bridge

Intent classification uses LangChain structured outputs with strict Pydantic schemas,
dedicated fast-path router model configuration, and end-to-end telemetry profiling.
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime
from typing import Any, Dict, Literal, Optional, Tuple

import requests
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config import (
    ASSISTANT_SYSTEM_PROMPT,
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_FALLBACK_TEXT_MODEL,
    GROQ_ROUTER_MODEL,
    GROQ_TEXT_MODEL,
    KIMI_API_KEY,
    KIMI_BASE_URL,
    KIMI_TEXT_MODEL,
)
from memory import MemoryManager
from vision import VisionModule


class RouteIntent(BaseModel):
    """Structured output schema for ARGUS intent classification."""
    intent: Literal["ocr", "currency", "note", "object", "scene", "time", "date", "browser", "general"] = Field(
        description="The primary intent classification for the visually impaired user query."
    )


class AssistantEngine:
    """
    Central intelligence module for ARGUS.
    Routes user queries to specialized subagents based on intent.
    Supports dedicated fast-path router models and precision telemetry.
    """

    def __init__(
        self,
        memory: MemoryManager,
        vision: VisionModule,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        companion_url: str = "http://127.0.0.1:8000/voice/command",
        router_model: Optional[str] = None,
        router_base_url: Optional[str] = None,
    ):
        self.memory = memory
        self.vision = vision
        self.companion_url = os.getenv("COMPANION_SERVER_URL", companion_url)
        self._local_detector = None

        # Prioritize Groq with Llama 3.3 70B if GROQ_API_KEY is available
        if GROQ_API_KEY and not api_key:
            api_key = GROQ_API_KEY
            base_url = GROQ_BASE_URL
            model = GROQ_TEXT_MODEL  # "llama-3.3-70b-versatile"
        elif not api_key:
            api_key = KIMI_API_KEY
            base_url = KIMI_BASE_URL
            model = KIMI_TEXT_MODEL

        self.model = model
        self.client = None
        if api_key:
            try:
                self.client = ChatOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    temperature=0,
                    request_timeout=10.0,
                )
                print(f"[AssistantEngine] LLM client initialized: {model} on {base_url}")
            except Exception as e:
                print(f"[AssistantEngine] ChatOpenAI init failed: {e}")

        # Fallback to Groq if main client unavailable
        if not self.client and GROQ_API_KEY:
            try:
                self.client = ChatOpenAI(
                    api_key=GROQ_API_KEY,
                    base_url=GROQ_BASE_URL,
                    model=GROQ_TEXT_MODEL,
                    temperature=0,
                )
                print(f"[AssistantEngine] Using Groq LLM as text engine: {GROQ_TEXT_MODEL}")
            except Exception as e:
                print(f"[AssistantEngine] Groq ChatOpenAI fallback failed: {e}")

        if not self.client:
            print("[AssistantEngine] Warning: No valid LLM client configured (GROQ_API_KEY / KIMI_API_KEY missing).")

        # Initialize dedicated fast-path router client if specified (or Groq router default)
        if not router_model and GROQ_API_KEY and base_url == GROQ_BASE_URL:
            router_model = GROQ_ROUTER_MODEL
            router_base_url = GROQ_BASE_URL

        self.router_client = self.client
        if router_model and api_key:
            try:
                self.router_client = ChatOpenAI(
                    api_key=api_key,
                    base_url=router_base_url or base_url,
                    model=router_model,
                    temperature=0,
                    request_timeout=3.0,
                )
                print(f"[AssistantEngine] Fast-path router model active: {router_model}")
            except Exception as e:
                print(f"[AssistantEngine] Dedicated router client init notice: {e}")
                self.router_client = self.client

        # Separate per-model Groq rate-limit fallback for conversational text
        self.fallback_client = None
        if GROQ_API_KEY and GROQ_FALLBACK_TEXT_MODEL and GROQ_FALLBACK_TEXT_MODEL != model:
            try:
                self.fallback_client = ChatOpenAI(
                    api_key=GROQ_API_KEY,
                    base_url=GROQ_BASE_URL,
                    model=GROQ_FALLBACK_TEXT_MODEL,
                    temperature=0.3,
                    reasoning_effort="low",
                    request_timeout=10.0,
                )
            except Exception:
                self.fallback_client = None

        # Initialize LangGraph StateGraph
        try:
            from agent_graph import build_argus_graph
            self.graph = build_argus_graph(self)
        except Exception as e:
            print(f"[AssistantEngine] LangGraph init notice: {e}")
            self.graph = None

    @property
    def local_detector(self):
        """Lazy loader for offline YOLO / OCR edge detector."""
        if self._local_detector is None:
            try:
                from yolo_detector import YOLODetector
                self._local_detector = YOLODetector()
            except Exception as e:
                print(f"[AssistantEngine] Local YOLODetector fallback unavailable: {e}")
        return self._local_detector

    # ── Intent Classification (LangChain Structured Output) ─────

    def classify_intent(self, query: str) -> str:
        """
        Classify user query into one of: ocr, currency, note, object, scene, time, date, browser, general.
        Uses fast deterministic regex rules with LangChain structured output fallback.
        """
        q_lower = query.lower().strip()

        # Fast-path 1: Browser commands
        browser_triggers = [
            "open youtube", "open google", "open amazon", "open wikipedia", "open reddit",
            "open tab", "new tab", "search for", "search google", "search on google",
            "search youtube", "search on youtube", "play on youtube", "go to youtube",
            "scroll down", "scroll up", "click on", "fill in", "navigate to "
        ]
        if any(trigger in q_lower for trigger in browser_triggers) or q_lower.startswith(("open ", "go to ")):
            # Distinguish from opening a note/memo or opening camera
            if not any(k in q_lower for k in ["note", "memo", "camera", "door"]):
                return "browser"

        # Fast-path 2: Time & Date
        if any(k in q_lower for k in ["what time is it", "current time", "tell me the time", "what's the time"]):
            return "time"
        if any(k in q_lower for k in ["what date is it", "today's date", "what is today's date", "which day is today"]):
            return "date"

        # Fast-path 3: Scene description commands (0ms instant route)
        if any(
            k in q_lower
            for k in (
                "describe the scene",
                "describe scene",
                "describe my surroundings",
                "describe surroundings",
                "what is around me",
                "what is ahead",
                "what's ahead",
                "what do you see",
                "any obstacles",
                "is my path clear",
            )
        ):
            return "scene"

        # Fast-path 4: Notes & reminders (check before currency so "my notes" is never misrouted)
        if any(
            k in q_lower
            for k in (
                "take a note",
                "save a note",
                "make a note",
                "note down",
                "read my notes",
                "check my notes",
                "my notes",
                "my reminders",
                "remind me",
            )
        ):
            return "note"

        # Fast-path 5: Indian currency recognition
        if any(
            k in q_lower
            for k in (
                "currency",
                "rupee",
                "rupees",
                "banknote",
                "what note is this",
                "which note is this",
                "note in my hand",
                "value of this note",
                "identify the note",
                "how much cash",
                "how much money",
            )
        ):
            return "currency"

        # Fast-path 6: OCR / reading printed text
        if any(
            k in q_lower
            for k in (
                "read text",
                "read the text",
                "read this text",
                "read this",
                "read sign",
                "read the sign",
                "read signboard",
                "read label",
                "read the label",
                "what does it say",
                "what is written",
                "ocr",
            )
        ):
            return "ocr"

        # Fast-path 7: Object location queries
        if any(
            k in q_lower
            for k in (
                "detect objects",
                "identify objects",
                "what objects",
                "what is in front",
                "what's in front",
                "what am i holding",
                "what is on the table",
            )
        ):
            return "object"

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are the Supervisor Router for ARGUS, an AI smart glasses system for visually impaired users. "
             "Classify the user's spoken query into exactly ONE intent.\n\n"
             "Intent definitions:\n"
             "- ocr: Reading text, documents, signboards, labels, or printed words from the camera.\n"
             "- currency: Identifying Indian banknotes (₹10, ₹20, ₹50, ₹100, ₹200, ₹500), cash, coins, or denominations.\n"
             "- note: Saving personal reminders, dictating memos, or reading back saved notes/reminders.\n"
             "- object: Locating objects, identifying what the user is holding, or detecting items nearby.\n"
             "- scene: Describing the surroundings, hazards, environment, or what is ahead.\n"
             "- browser: Web browsing actions, web search, looking up online news or articles, opening websites or videos, controlling browser tabs (e.g. 'open YouTube', 'give me today\'s news', 'search Google for weather', 'go to wikipedia', 'play music on youtube', 'check flight prices', 'open amazon', 'show me latest tech news').\n"
             "- time: Inquiring about the current time.\n"
             "- date: Inquiring about the current date or day of the week.\n"
             "- general: General conversation, greetings, or any query that does not fit the above.\n\n"
             "DISAMBIGUATION RULE (CRITICAL):\n"
             "In Indian English, 'note' can mean a physical currency banknote OR a personal text reminder.\n"
             "- If the user refers to physical cash, rupees, bills, or money (e.g. 'what note is this', "
             "'value of note', 'note in my hand'), classify as 'currency'.\n"
             "- If the user refers to personal reminders, memos, or saved text (e.g. 'read my notes', "
             "'take a note', 'save a reminder'), classify as 'note'.\n\n"
             "Return ONLY the intent classification."),
            ("human", "{query}"),
        ])

        try:
            active_client = self.router_client or self.client
            if active_client:
                chain = prompt | active_client.with_structured_output(RouteIntent)
                result = chain.invoke({"query": query})
                return result.intent
            return "general"
        except Exception as e:
            print(f"[AssistantEngine] Intent classification fallback to 'general' ({type(e).__name__}): {e}")
            return "general"

    # ── Supervisor Agent Routing (LangGraph) ──────────────

    def process(self, query: str) -> Tuple[str, str, Optional[object], Dict[str, float]]:
        """
        Supervisor Agent main entry point:
        Executes query through the LangGraph StateGraph workflow with telemetry profiling.

        Returns:
            Tuple of (response_text, intent_type, extra_data, metrics_dict).
        """
        if not query or not query.strip():
            return (
                "I didn't catch that. Could you please repeat?",
                "empty",
                None,
                {"router_latency_ms": 0.0, "node_latency_ms": 0.0, "total_latency_ms": 0.0},
            )

        # Execute through LangGraph StateGraph if available
        if self.graph:
            initial_state = {
                "user_query": query,
                "intent": "general",
                "pil_image": None,
                "response": "",
                "history": [],
                "error": None,
                "metrics": {},
            }
            try:
                final_state = self.graph.invoke(initial_state)
                response = final_state.get("response", "")
                intent = final_state.get("intent", "general")
                pil_image = final_state.get("pil_image", None)
                metrics = final_state.get("metrics", {})
                return response, intent, pil_image, metrics
            except Exception as e:
                print(f"[LangGraph] Execution fallback: {e}")

        # Fallback direct routing with manual timing
        t0_router = time.perf_counter()
        intent = self.classify_intent(query)
        router_ms = (time.perf_counter() - t0_router) * 1000.0

        t0_node = time.perf_counter()
        if intent == "currency":
            response, intent, pil_image = self._handle_currency(query)
        elif intent == "ocr":
            response, intent, pil_image = self._handle_ocr(query)
        elif intent == "object":
            response, intent, pil_image = self._handle_object(query)
        elif intent == "scene":
            response, intent, pil_image = self._handle_scene(query)
        elif intent == "browser":
            response, intent, pil_image = self._handle_browser(query)
        elif intent == "note":
            response, intent, pil_image = self._handle_note(query)
        elif intent == "time":
            response, intent, pil_image = self._handle_time(query)
        elif intent == "date":
            response, intent, pil_image = self._handle_date(query)
        else:
            response, intent, pil_image = self._handle_general(query)
        node_ms = (time.perf_counter() - t0_node) * 1000.0

        metrics = {
            "router_latency_ms": router_ms,
            "node_latency_ms": node_ms,
            "total_latency_ms": router_ms + node_ms,
        }
        return response, intent, pil_image, metrics

    # ── Text Generation ──────────────────────────────────

    def _generate_text(self, prompt: str) -> str:
        """Generate spoken conversational text using Groq open-weights models with per-model fallback."""
        messages = [
            ("system", ASSISTANT_SYSTEM_PROMPT),
            ("human", prompt),
        ]
        clients = [c for c in (self.client, self.fallback_client) if c is not None]
        for client in clients:
            try:
                response = client.invoke(messages, max_tokens=180, temperature=0.5)
                raw = str(response.content or "")
                answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
                if answer:
                    return answer
            except Exception as e:
                print(f"[AssistantEngine] API text generation failed ({getattr(client, 'model_name', 'llm')}): {e}")

        return "I'm having a little trouble reaching the online assistant right now, but I can still check what's around you, read text, count currency, keep notes, and tell the time."

    # ── Intent Handlers ──────────────────────────────────

    def _handle_scene(self, query: str) -> Tuple[str, str, Optional[object]]:
        """Handle scene description requests via Vision with defensive fallbacks."""
        if not self.vision:
            response = "Sorry, the camera system is not available right now."
            self.memory.add_interaction(query, response)
            return response, "scene", None

        pil_image = None
        try:
            description, pil_image = self.vision.describe_with_question(query)
            if description and not description.startswith("Error occurred:"):
                self.memory.add_interaction(query, description)
                return description, "scene", pil_image
            raise RuntimeError(description)
        except Exception as e:
            print(f"[AssistantEngine] Cloud Scene API error: {e}")
            try:
                if pil_image is None:
                    pil_image = self.vision._capture_pil()
                if pil_image and self.local_detector and self.local_detector.object_model:
                    fallback_desc = self.local_detector.detect_objects(pil_image)
                    response = fallback_desc
                    self.memory.add_interaction(query, response)
                    return response, "scene", pil_image
            except Exception as fe:
                print(f"[AssistantEngine] Offline scene fallback failed: {fe}")

            response = "I can't see through the glasses camera right now. Please check that the camera is on and connected, and try again."
            self.memory.add_interaction(query, response)
            return response, "scene", pil_image

    def _handle_currency(self, query: str) -> Tuple[str, str, Optional[object]]:
        """Handle Indian currency detection subagent requests with defensive fallbacks."""
        if not self.vision:
            response = "Sorry, the camera system is not available right now."
            self.memory.add_interaction(query, response)
            return response, "currency", None

        pil_image = None
        try:
            description, pil_image = self.vision.detect_currency(query)

            # Safety Refusal Fallback: If VLM triggered a false-positive guardrail, read printed note text
            refusal_triggers = ["can't assist", "cannot assist", "can't help", "cannot help", "sorry, but i can't"]
            if any(trig in description.lower() for trig in refusal_triggers) and pil_image is not None:
                ocr_desc, _ = self.vision.read_text_ocr("Read the banknote number and denomination value on this note", frame=pil_image)
                if ocr_desc and not any(trig in ocr_desc.lower() for trig in refusal_triggers):
                    description = ocr_desc

            if description and not description.startswith("Error occurred:"):
                self.memory.add_interaction(query, description)
                return description, "currency", pil_image
            raise RuntimeError(description)
        except Exception as e:
            print(f"[AssistantEngine] Cloud Currency API error: {e}")
            try:
                if pil_image is None:
                    pil_image = self.vision._capture_pil()
                if pil_image and self.local_detector and self.local_detector.currency_model:
                    fallback_desc = self.local_detector.detect_currency(pil_image)
                    response = fallback_desc
                    self.memory.add_interaction(query, response)
                    return response, "currency", pil_image
            except Exception as fe:
                print(f"[AssistantEngine] Offline currency fallback failed: {fe}")

            response = "I couldn't make out the currency note clearly. Try holding it slightly flatter in front of the glasses and ask me again."
            self.memory.add_interaction(query, response)
            return response, "currency", pil_image

    def _handle_ocr(self, query: str) -> Tuple[str, str, Optional[object]]:
        """Handle Text/OCR subagent requests with defensive fallbacks."""
        if not self.vision:
            response = "Sorry, the camera system is not available right now."
            self.memory.add_interaction(query, response)
            return response, "ocr", None

        pil_image = None
        try:
            description, pil_image = self.vision.read_text_ocr(query)
            if description and not description.startswith("Error occurred:"):
                self.memory.add_interaction(query, description)
                return description, "ocr", pil_image
            raise RuntimeError(description)
        except Exception as e:
            print(f"[AssistantEngine] Cloud OCR API error: {e}")
            try:
                if pil_image is None:
                    pil_image = self.vision._capture_pil()
                if pil_image and self.local_detector:
                    fallback_desc = self.local_detector.read_text(pil_image)
                    if (
                        fallback_desc
                        and "No clear text found" not in fallback_desc
                        and "No text detected" not in fallback_desc
                        and "couldn't spot clear text" not in fallback_desc.lower()
                    ):
                        response = fallback_desc
                        self.memory.add_interaction(query, response)
                        return response, "ocr", pil_image
            except Exception as fe:
                print(f"[AssistantEngine] Offline OCR fallback failed: {fe}")

            response = "I couldn't read the text clearly. Try holding the page a little steadier in front of the glasses."
            self.memory.add_interaction(query, response)
            return response, "ocr", pil_image

    def _handle_object(self, query: str) -> Tuple[str, str, Optional[object]]:
        """Handle Object Location Subagent requests with defensive fallbacks."""
        if not self.vision:
            response = "Sorry, the camera system is not available right now."
            self.memory.add_interaction(query, response)
            return response, "object", None

        pil_image = None
        try:
            description, pil_image = self.vision.detect_objects(query)
            if description and not description.startswith("Error occurred:"):
                self.memory.add_interaction(query, description)
                return description, "object", pil_image
            raise RuntimeError(description)
        except Exception as e:
            print(f"[AssistantEngine] Cloud Object API error: {e}")
            try:
                if pil_image is None:
                    pil_image = self.vision._capture_pil()
                if pil_image and self.local_detector and self.local_detector.object_model:
                    fallback_desc = self.local_detector.detect_objects(pil_image)
                    response = fallback_desc
                    self.memory.add_interaction(query, response)
                    return response, "object", pil_image
            except Exception as fe:
                print(f"[AssistantEngine] Offline object fallback failed: {fe}")

            response = "I couldn't see what's around you clearly right now. Please try again in a moment."
            self.memory.add_interaction(query, response)
            return response, "object", pil_image

    def _handle_browser(self, query: str) -> Tuple[str, str, None]:
        """
        Handle browser automation subagent requests.
        Dispatches the command payload to the local FastAPI companion server bridge.
        """
        payload = {"command": query, "source": "argus_agent"}
        try:
            res = requests.post(self.companion_url, json=payload, timeout=2.0)
            if res.status_code == 200:
                response = f"Executing web action: {query}"
            else:
                response = "Unable to reach the browser companion. Please make sure the ARGUS desktop bridge is running."
        except requests.RequestException:
            response = "Unable to reach the browser companion. Please make sure the ARGUS desktop bridge is running."
        except Exception as e:
            print(f"[AssistantEngine] Browser dispatch exception: {e}")
            response = "Unable to reach the browser companion. Please make sure the ARGUS desktop bridge is running."

        self.memory.add_interaction(query, response)
        return response, "browser", None

    def _handle_note(self, query: str) -> Tuple[str, str, None]:
        """
        Handle note-taking and note-reading requests.
        Differentiates between saving a new reminder vs. retrieving saved notes.
        """
        read_note_patterns = [
            r"\b(?:read|list|show|check|tell|get|what are|what do i have in)\b.*\bnotes?\b",
            r"\bmy notes\b",
            r"\bmy reminders\b",
            r"\bwhat did i (?:write|save|note)\b",
            r"\bcheck (?:my )?notes\b",
        ]

        is_read_query = any(re.search(p, query, re.IGNORECASE) for p in read_note_patterns)

        if is_read_query:
            saved_notes = self.memory.get_notes()
            if not saved_notes:
                response = "You don't have any saved notes yet."
            elif len(saved_notes) == 1:
                response = f"You have one saved note: {saved_notes[0]['text']}."
            else:
                notes_formatted = ", ".join(f"{i+1}. {n['text']}" for i, n in enumerate(saved_notes))
                response = f"Here are your {len(saved_notes)} saved notes: {notes_formatted}"
        else:
            note_content = self._extract_note_content(query)
            self.memory.add_note(note_content)
            response = f"Got it, I've saved that note for you: {note_content}."

        self.memory.add_interaction(query, response)
        return response, "note", None

    def _handle_time(self, _query: str) -> Tuple[str, str, None]:
        """Handle time queries."""
        now = datetime.now()
        response = f"It's {now.strftime('%I:%M %p').lstrip('0')} right now."
        self.memory.add_interaction("What time is it?", response)
        return response, "time", None

    def _handle_date(self, _query: str) -> Tuple[str, str, None]:
        """Handle date queries."""
        now = datetime.now()
        response = f"Today is {now.strftime('%A, %B')} {now.day}, {now.year}."
        self.memory.add_interaction("What's the date?", response)
        return response, "date", None

    def _handle_general(self, query: str) -> Tuple[str, str, None]:
        """Handle general conversational queries via Kimi K2."""
        try:
            history_text = self.memory.get_history_as_text()
            context_block = (
                f"\n\nRecent conversation:\n{history_text}" if history_text else ""
            )

            prompt = (
                f"{context_block}\n\n"
                f"User: {query}\n"
                f"ARGUS:"
            )

            answer = self._generate_text(prompt)
            self.memory.add_interaction(query, answer)
            return answer, "general", None

        except Exception as e:
            print(f"[AssistantEngine] General handler error: {e}")
            response = "I'm sorry, I encountered an issue processing your request."
            self.memory.add_interaction(query, response)
            return response, "general", None

    # ── Utility ──────────────────────────────────────────

    @staticmethod
    def _extract_note_content(query: str) -> str:
        """Extract the actual note content from a note-taking command."""
        patterns = [
            r"(?:take a note|note down|save a note|make a note)\s*(?:saying|that|to)?\s+(.+)",
            r"(?:remember|remind me)\s*(?:that|to|about)?\s+(.+)",
            r"(?:write down|jot down|record)\s*(?:that)?\s+(.+)",
            r"(?:save)\s*(?:that)?\s+(.+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group(1).strip().rstrip(".")

        return query.strip().rstrip(".")
