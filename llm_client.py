"""Gemini wrapper (google-genai) with retries, multimodal parts and exact token logging.

Every model call appends one JSON line to evaluation/usage_log.jsonl. usage_report.py (next step)
aggregates that file, so the report always reflects real calls.
"""
from __future__ import annotations

import json
import mimetypes
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

import config

try:  # optional: load GEMINI_API_KEY from code/.env or the repo root .env
    from dotenv import load_dotenv

    load_dotenv(config.CODE_DIR / ".env")
    load_dotenv(config.REPO_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

_log_lock = threading.Lock()


def log_usage(record: dict[str, Any], path: Path | None = None) -> None:
    path = path or config.USAGE_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock, open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _to_schema(types, node: dict[str, Any]):
    """Convert the lower-case JSON-schema dict in schemas.py into a google-genai Schema."""
    kw: dict[str, Any] = {"type": node["type"].upper()}
    if node.get("nullable"):
        kw["nullable"] = True
    if "enum" in node:
        kw["enum"] = node["enum"]
    if node["type"] == "object":
        kw["properties"] = {k: _to_schema(types, v) for k, v in node["properties"].items()}
        if node.get("required"):
            kw["required"] = node["required"]
    if node["type"] == "array":
        kw["items"] = _to_schema(types, node["items"])
    return types.Schema(**kw)


class GeminiClient:
    """Tool-loop and JSON generation against Gemini. One instance is shared by all worker threads."""

    def __init__(self, model: str | None = None):
        from google import genai
        from google.genai import types

        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (environment variable or code/.env).")
        self.genai, self.types = genai, types
        self.client = genai.Client(api_key=key)
        self.model = model or config.MODEL

    # -- plumbing ------------------------------------------------------------------------------------
    def _config(self, system: str, tools=None, schema: dict | None = None):
        t = self.types
        kw: dict[str, Any] = {"system_instruction": system, "temperature": config.TEMPERATURE}
        if config.THINKING_BUDGET not in ("", None):
            kw["thinking_config"] = t.ThinkingConfig(thinking_budget=int(config.THINKING_BUDGET))
        if tools:
            kw["tools"] = tools
            kw["automatic_function_calling"] = t.AutomaticFunctionCallingConfig(disable=True)
        if schema:
            kw["response_mime_type"] = "application/json"
            kw["response_schema"] = _to_schema(t, schema)
        return t.GenerateContentConfig(**kw)

    def _call(self, contents, cfg, case_id: str, role: str, step: int):
        for attempt in range(config.MAX_RETRIES):
            t0 = time.time()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
                break
            except Exception as exc:  # noqa: BLE001
                code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                retriable = code in (429, 500, 502, 503, 504) or isinstance(exc, (ConnectionError, TimeoutError))
                if not retriable or attempt == config.MAX_RETRIES - 1:
                    raise
                time.sleep(min(60.0, 2 ** attempt + random.random()))
        u = getattr(resp, "usage_metadata", None)
        g = lambda name: int(getattr(u, name, 0) or 0) if u else 0  # noqa: E731
        log_usage({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "case_id": case_id, "role": role, "step": step,
            "provider": "google", "model": self.model,
            "input_tokens": g("prompt_token_count"), "output_tokens": g("candidates_token_count"),
            "thinking_tokens": g("thoughts_token_count"), "tool_use_prompt_tokens": g("tool_use_prompt_token_count"),
            "cached_input_tokens": g("cached_content_token_count"), "total_tokens": g("total_token_count"),
            "latency_s": round(time.time() - t0, 2),
        })
        return resp

    def media_part(self, path: Path):
        t = self.types
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.stat().st_size <= config.INLINE_MEDIA_LIMIT_BYTES:
            return t.Part.from_bytes(data=path.read_bytes(), mime_type=mime)
        f = self.client.files.upload(file=str(path))
        for _ in range(60):  # wait until the uploaded video is processed
            state = getattr(getattr(f, "state", None), "name", str(getattr(f, "state", "")))
            if state in ("ACTIVE", "None", ""):
                break
            if state == "FAILED":
                raise RuntimeError(f"media upload failed for {path}")
            time.sleep(2)
            f = self.client.files.get(name=f.name)
        return t.Part.from_uri(file_uri=f.uri, mime_type=mime)

    # -- public API --------------------------------------------------------------------------------------
    def run_tool_loop(self, system: str, user_text: str, tool_specs: list[dict], executor: Callable,
                      case_id: str, role: str = "investigate") -> dict[str, Any]:
        """Let the model call tools until it answers in text. executor(name, args) -> (result_dict, [media paths])."""
        t = self.types
        decls = [t.FunctionDeclaration(
            name=s["name"], description=s["description"],
            parameters=t.Schema(type="OBJECT",
                                properties={k: t.Schema(type=v["type"].upper(), description=v.get("description", ""))
                                            for k, v in s["parameters"].items()},
                                required=s.get("required", []))) for s in tool_specs]
        cfg = self._config(system, tools=[t.Tool(function_declarations=decls)])
        contents = [t.Content(role="user", parts=[t.Part.from_text(text=user_text)])]
        calls: list[dict] = []
        text = ""
        for step in range(config.MAX_TOOL_STEPS):
            resp = self._call(contents, cfg, case_id, role, step)
            cand = resp.candidates[0].content if resp.candidates else None
            fcs = list(resp.function_calls or [])
            if not fcs:
                text = resp.text or ""
                break
            contents.append(cand)
            reply_parts, media_parts = [], []
            for fc in fcs:
                args = dict(fc.args or {})
                try:
                    result, media = executor(fc.name, args)
                except Exception as exc:  # noqa: BLE001
                    result, media = {"error": f"{type(exc).__name__}: {exc}"}, []
                calls.append({"name": fc.name, "args": args, "result": result, "media": [str(m) for m in media]})
                reply_parts.append(t.Part.from_function_response(name=fc.name, response={"result": result}))
                for m in media:
                    media_parts += [t.Part.from_text(text=f"Media for {args.get('ad_id', 'requested ad')} ({m.name}):"),
                                    self.media_part(m)]
            contents.append(t.Content(role="user", parts=reply_parts))
            if media_parts:
                contents.append(t.Content(role="user", parts=media_parts))
        else:  # ran out of steps: ask for a text wrap-up with no further tool use
            contents.append(t.Content(role="user", parts=[t.Part.from_text(
                text="Stop calling tools. Write your analysis notes now.")]))
            resp = self._call(contents, self._config(system), case_id, role, config.MAX_TOOL_STEPS)
            text = resp.text or ""
        return {"text": text, "calls": calls}

    def generate_json(self, system: str, user_text: str, schema: dict, case_id: str, role: str = "plan") -> dict:
        t = self.types
        cfg = self._config(system, schema=schema)
        contents = [t.Content(role="user", parts=[t.Part.from_text(text=user_text)])]
        last_err = None
        for attempt in range(2):  # one retry if the JSON is malformed
            resp = self._call(contents, cfg, case_id, role, attempt)
            try:
                return json.loads(resp.text)
            except (TypeError, ValueError) as exc:
                last_err = exc
        raise ValueError(f"model returned invalid JSON: {last_err}")
