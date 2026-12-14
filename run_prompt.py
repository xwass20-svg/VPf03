#!/usr/bin/env python3
"""Один промпт из prompts.json → GenAPI в OpenAI-формате.

Как в уроке: роль уходит system-сообщением, температура задаётся явно.
По умолчанию temperature=0.2. Ключ берётся из .env этого проекта или из ../VPf02/.env.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS_PATH = ROOT / "prompts.json"
SIBLING_ENV = ROOT.parent / "VPf02" / ".env"
API_URL = "https://proxy.gen-api.ru/v1/chat/completions"


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_prompts() -> list[dict]:
    data = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    return data["prompts"]


def build_user_message(prompt: dict, user_input: str) -> str:
    return (
        f"Контекст: {prompt['context']}\n\n"
        f"Задача: {prompt['question']}\n\n"
        f"Формат ответа: {prompt['format']}\n\n"
        f"Входные данные:\n{user_input}"
    )


def extract_json(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[: cleaned.rfind("```")]
        cleaned = cleaned.strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    return value


def send_request(
    *,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    prompt: dict,
    user_input: str,
) -> dict:
    messages = [
        {"role": "system", "content": prompt["role"]},
        {"role": "user", "content": build_user_message(prompt, user_input)},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(request, timeout=90, context=context) as response:
            body = json.loads(response.read().decode("utf-8"))
            request_id = response.headers.get("x-request-id") or response.headers.get(
                "x-genapi-request-id"
            )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"GenAPI HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Сеть/GenAPI недоступны: {exc}") from exc

    try:
        text = body["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise SystemExit(f"Не удалось разобрать ответ: {body}") from exc

    usage = body.get("usage") or {}
    return {
        "model": body.get("model") or model,
        "request_id": request_id or body.get("id"),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "text": text.strip(),
        "system": prompt["role"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогон промпта из prompts.json")
    parser.add_argument("--id", type=int, required=True, help="id промпта в prompts.json")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--model", default=os.getenv("MODEL", "gpt-4o-mini"))
    args = parser.parse_args()

    load_env_file(ROOT / ".env")
    load_env_file(SIBLING_ENV)

    api_key = os.getenv("GENAPI_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "Не найден GENAPI_KEY. Положите его в .env или оставьте ключ в ../VPf02/.env."
        )

    model = os.getenv("MODEL", args.model).strip() or args.model
    prompts = load_prompts()
    selected = next((item for item in prompts if item["id"] == args.id), None)
    if selected is None:
        raise SystemExit(f"Промпт id={args.id} не найден. Доступны: {[p['id'] for p in prompts]}")

    user_input = selected.get("test_input", "").strip()
    print(f"Промпт: {selected['name']}")
    print(f"Модель: {model}")
    print(f"temperature: {args.temperature}")
    print(f"max_tokens: {args.max_tokens}")
    print("Системные инструкции: роль из prompts.json")

    result = send_request(
        api_key=api_key,
        model=model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        prompt=selected,
        user_input=user_input,
    )

    parsed = extract_json(result["text"])
    out_path = ROOT / f"response-v{args.id}.json"
    log_path = ROOT / f"run-v{args.id}.json"
    if parsed is not None:
        out_path.write_text(
            json.dumps(parsed, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        out_path.write_text(result["text"] + "\n", encoding="utf-8")

    log = {key: value for key, value in result.items() if key != "text"}
    log["json_ok"] = parsed is not None
    log["saved_to"] = out_path.name
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"request_id: {result['request_id']}")
    print(
        "tokens: "
        f"in={result['prompt_tokens']} "
        f"out={result['completion_tokens']} "
        f"total={result['total_tokens']}"
    )
    print(f"JSON: {'да' if parsed is not None else 'нет'}")
    print(f"Файл: {out_path.name}")
    print(result["text"])


if __name__ == "__main__":
    main()
