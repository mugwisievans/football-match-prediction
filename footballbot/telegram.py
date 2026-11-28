"""Send the highlights to Telegram. Needs secrets.toml (never share it):

[telegram]
token = "123456:ABC..."   # from @BotFather
chat_id = "123456789"     # from `python -m footballbot telegram-setup` after you message the bot
"""
from __future__ import annotations

import tomllib

import requests

from . import config

SECRETS = config.ROOT / "secrets.toml"


def _cfg() -> dict:
    if not SECRETS.exists():
        raise SystemExit("secrets.toml not found. Copy secrets.example.toml to secrets.toml and fill it in.")
    return tomllib.loads(SECRETS.read_text(encoding="utf-8"))["telegram"]


def find_chat_id() -> list[tuple[str, str]]:
    """After you send any message to your bot, list the chats it can see."""
    tok = _cfg()["token"]
    r = requests.get(f"https://api.telegram.org/bot{tok}/getUpdates", timeout=30)
    r.raise_for_status()
    out = []
    for u in r.json().get("result", []):
        chat = (u.get("message") or {}).get("chat") or {}
        if chat:
            out.append((str(chat["id"]), chat.get("username") or chat.get("title") or ""))
    return sorted(set(out))


def send(text: str) -> None:
    c = _cfg()
    for i in range(0, len(text), 3900):  # Telegram limit is 4096 characters
        r = requests.post(f"https://api.telegram.org/bot{c['token']}/sendMessage",
                          data={"chat_id": c["chat_id"], "text": text[i:i + 3900]}, timeout=30)
        r.raise_for_status()
