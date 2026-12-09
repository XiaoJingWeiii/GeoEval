"""OpenAI 兼容接口的 LLM 客户端，含 JSON 解析与 JSON 验证器（修复）。"""

import json
import re
import socket
import time
from http import client as http_client
from urllib import error, request

from geoeval.prompts import build_json_repair_prompt

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMHTTPError(RuntimeError):
    def __init__(self, status_code, body):
        self.status_code = status_code
        self.body = body
        super().__init__(f"LLM HTTP {status_code}: {body[:500]}")


class LLMNetworkError(RuntimeError):
    pass


class LLMJSONRepairError(ValueError):
    pass


def parse_json_response(content):
    """解析模型输出：去掉 ```json 包裹；整体失败时取第一个 {...} 片段。"""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


class LLMClient:
    def __init__(self, llm_settings, json_validator=True, repair_attempts=1, max_chars=120000):
        self.cfg = llm_settings
        self.json_validator = json_validator
        self.repair_attempts = max(1, int(repair_attempts))
        self.max_chars = max_chars

    # ------------------------------------------------------------------ 对外接口
    def chat_json(self, prompt):
        """发送 prompt，返回解析后的 JSON；解析失败时（若开启）调用 JSON 验证器修复。"""
        content = self._complete(prompt, temperature=self.cfg.temperature, top_p=self.cfg.top_p)
        try:
            return parse_json_response(content)
        except json.JSONDecodeError as exc:
            if not self.json_validator:
                raise
            return self.repair_json(content, f"JSON 解析失败: {exc}", source_prompt=prompt)

    def repair_json(self, candidate, error_message, expected_requirements=None, source_prompt=None):
        """JSON 验证器：把不合法/结构不合规的输出交回同一模型，只修复格式与结构。"""
        if not self.json_validator:
            raise LLMJSONRepairError(f"JSON 验证器未开启，原始错误: {error_message}")
        raw = candidate if isinstance(candidate, str) else json.dumps(candidate, ensure_ascii=False, indent=2)
        last_error = None
        for attempt in range(1, self.repair_attempts + 1):
            print(f"[JSON验证器] 修复 {attempt}/{self.repair_attempts}: {error_message}", flush=True)
            prompt = build_json_repair_prompt(
                _clip(raw, self.max_chars),
                error_message,
                expected_requirements,
                _clip(source_prompt or "", 20000),
            )
            repaired = self._complete(prompt, temperature=0)
            try:
                return parse_json_response(repaired)
            except json.JSONDecodeError as exc:
                last_error = exc
                raw = repaired
                error_message = f"修复后的 JSON 仍解析失败: {exc}"
        raise LLMJSONRepairError(f"JSON 验证器修复失败: {last_error}")

    # ------------------------------------------------------------------ HTTP
    def _complete(self, prompt, temperature=None, top_p=None):
        if not self.cfg.api_key:
            raise ValueError("缺少 API Key，请设置环境变量 AIHUBMIX_API_KEY。")
        payload = {
            "model": self.cfg.api_model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p

        url = f"{self.cfg.base_url.rstrip('/')}/chat/completions"
        while True:
            try:
                data = self._post(url, payload)
                return data["choices"][0]["message"]["content"]
            except LLMHTTPError as exc:
                # 部分模型不支持 response_format / temperature / top_p，去掉后重试。
                body = exc.body.lower()
                if "response_format" in payload and ("response_format" in body or "json_object" in body):
                    payload.pop("response_format")
                    continue
                sampling = [k for k in ("temperature", "top_p") if k in payload]
                if sampling and any(s in body for s in ("temperature", "top_p", "unsupported parameter", "not support")):
                    for key in sampling:
                        payload.pop(key)
                    continue
                raise

    def _post(self, url, payload):
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"}
        body = json.dumps(payload).encode("utf-8")
        retries = max(1, int(self.cfg.retries))
        for attempt in range(1, retries + 1):
            req = request.Request(url, data=body, headers=headers, method="POST")
            try:
                with request.urlopen(req, timeout=self.cfg.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except error.HTTPError as exc:
                text = exc.read().decode("utf-8", errors="ignore")
                if exc.code in RETRYABLE_STATUS and attempt < retries:
                    time.sleep(self.cfg.retry_interval * attempt)
                    continue
                raise LLMHTTPError(exc.code, text) from exc
            except (error.URLError, TimeoutError, ConnectionResetError, http_client.RemoteDisconnected,
                    http_client.IncompleteRead, socket.timeout, OSError) as exc:
                if attempt < retries:
                    time.sleep(self.cfg.retry_interval * attempt)
                    continue
                raise LLMNetworkError(f"LLM 请求在 {retries} 次尝试后失败: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise ValueError("LLM 接口返回的 HTTP 响应不是 JSON。") from exc
        raise LLMNetworkError(f"LLM 请求在 {retries} 次尝试后失败。")


def _clip(text, max_chars):
    text = "" if text is None else str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n... [已截断 {len(text) - max_chars} 个字符] ..."
