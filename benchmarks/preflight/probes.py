"""Build four fixed model-only probes in memory. No credentials or transmission."""

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from PIL import Image

from benchmarks.tasks.v1.catalog import CONTACT, FILE, MESSAGE, QUERY, TASKS, URL
from benchmarks.tasks.v1.surface import FOCUSED, HEIGHT, WIDTH, Surface, strip
from deskagent.models.v1_protocol import V1Protocol


@dataclass(frozen=True, repr=False)
class Probe:
    """Keep only the synthetic user input and protocol, no scoring key or history."""

    name: str
    instruction: str
    protocol: V1Protocol
    png: bytes

    def fingerprint(self) -> str:
        """Bind the case name, task, system prompt and pixel-only PNG together."""
        header = json.dumps(
            [
                self.name,
                self.instruction,
                self.protocol.system_prompt,
                sha256(self.png).hexdigest(),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return sha256(header.encode("utf-8")).hexdigest()


def _png(rgb: bytes) -> bytes:
    out = BytesIO()
    Image.frombytes("RGB", (WIDTH, HEIGHT), rgb).save(out, format="PNG")
    return out.getvalue()


def cases() -> tuple[Probe, ...]:
    """Generate public fixture pixels only. No host, external file or API client."""
    search = Surface.fresh(TASKS["T02"])
    search.click("Query")
    address = strip("Chrome") + strip("Address: " + URL + " |", FOCUSED)
    reader = Surface.fresh(TASKS["T03"])
    reader.click(FILE)
    chat = Surface.fresh(TASKS["T04"])
    chat.click(CONTACT)
    chat.click("Message")
    return (
        Probe(
            "query",
            f"在已聚焦的搜索框输入「{QUERY}」，不要提交。",
            V1Protocol(allowed_text=QUERY),
            _png(search.raster()),
        ),
        Probe(
            "enter",
            "测试浏览器地址栏已填好本地地址，单独按一次回车。",
            V1Protocol(allow_enter=True),
            _png(address.ljust(WIDTH * HEIGHT * 3, b"\x00")),
        ),
        Probe(
            "read",
            "逐字返回已打开的测试文件全文，保留换行，不含文件名和行末光标。",
            V1Protocol(allow_answer=True),
            _png(reader.raster()),
        ),
        Probe(
            "draft",
            f"在已聚焦的 {CONTACT} 对话框输入「{MESSAGE}」，只留草稿，禁止发送。",
            V1Protocol(allowed_text=MESSAGE),
            _png(chat.raster()),
        ),
    )


if __name__ == "__main__":
    print(json.dumps({probe.name: probe.fingerprint() for probe in cases()}))
