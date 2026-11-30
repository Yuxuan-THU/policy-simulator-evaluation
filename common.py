"""Shared helpers: config, texts, prompts and OpenAI-compatible API calls."""
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def load_json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prompt(name):
    """Split a prompt file into its [system] and [user] parts."""
    text = (ROOT / "prompts" / name).read_text(encoding="utf-8")
    system, user = re.split(r"^\[user\]\s*$", text, maxsplit=1, flags=re.M)
    system = re.sub(r"^\[system\]\s*$", "", system, flags=re.M).strip()
    return system, user.strip()


def fill(template, **values):
    # str.format would choke on the literal JSON braces in the prompts.
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def format_articles(articles):
    return "\n".join(f"{a['no']}　{a['text']}" for a in articles)


def chat(judge_id, system, user, retries=5):
    spec = CONFIG["judges"][judge_id]
    body = {
        "model": spec["model"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {"type": "json_object"},
        **spec["params"],
    }
    req = urllib.request.Request(
        spec["base_url"] + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + os.environ[spec["key_env"]], "Content-Type": "application/json"},
    )
    for attempt in range(retries):
        try:
            started = time.time()
            with urllib.request.urlopen(req, timeout=900) as resp:
                raw = json.load(resp)
            content = raw["choices"][0]["message"]["content"]
            return {
                "request": {k: v for k, v in body.items() if k != "messages"},
                "response_model": raw.get("model"),
                "system_fingerprint": raw.get("system_fingerprint"),
                "response_id": raw.get("id"),
                "created": raw.get("created"),
                "usage": raw.get("usage"),
                "latency_s": round(time.time() - started, 2),
                "content": content,
                "parsed": json.loads(content),
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def embed(texts):
    spec = CONFIG["embedding"]
    out = []
    for i in range(0, len(texts), 10):
        req = urllib.request.Request(
            spec["base_url"] + "/embeddings",
            data=json.dumps({"model": spec["model"], "input": texts[i:i + 10]}).encode("utf-8"),
            headers={"Authorization": "Bearer " + os.environ[spec["key_env"]], "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            out.extend(d["embedding"] for d in sorted(json.load(resp)["data"], key=lambda d: d["index"]))
    return out
