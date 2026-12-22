"""PipeWire device discovery (``pw-dump``), read-only.

Lists physical/virtual microphones and outputs with their defaults. aivoice's
own nodes are marked so they are never offered as an input (that would feed
the converted voice back into itself).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

OWN_PREFIX = "aivoice"
VIRTUAL_MIC = "aivoice_mic"
VIRTUAL_SINK = "aivoice_sink"


class DeviceError(RuntimeError):
    pass


@dataclass
class Device:
    id: int
    name: str  # node.name, used as the stable target
    description: str
    kind: str  # input | output
    virtual: bool
    own: bool
    form_factor: str | None
    default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dump() -> list[dict[str, Any]]:
    exe = shutil.which("pw-dump")
    if not exe:
        raise DeviceError("pw-dump not found; PipeWire tools are required")
    try:
        proc = subprocess.run([exe], capture_output=True, text=True, timeout=10, check=False)  # noqa: S603
    except subprocess.TimeoutExpired as exc:
        raise DeviceError("pw-dump timed out") from exc
    if proc.returncode != 0:
        raise DeviceError("PipeWire is not reachable (pw-dump failed)")
    data = json.loads(proc.stdout or "[]")
    return data if isinstance(data, list) else []


def parse(objects: list[dict[str, Any]]) -> list[Device]:
    defaults: dict[str, str] = {}
    for o in objects:
        if (
            o.get("type") == "PipeWire:Interface:Metadata"
            and o.get("props", {}).get("metadata.name") == "default"
        ):
            for entry in o.get("metadata") or []:
                key, value = entry.get("key"), entry.get("value")
                if key in ("default.audio.sink", "default.audio.source") and isinstance(
                    value, dict
                ):
                    defaults[key] = str(value.get("name", ""))
    out = []
    for o in objects:
        if o.get("type") != "PipeWire:Interface:Node":
            continue
        props = (o.get("info") or {}).get("props") or {}
        mclass = props.get("media.class", "")
        if mclass.startswith("Audio/Source"):
            kind = "input"
        elif mclass == "Audio/Sink":
            kind = "output"
        else:
            continue
        name = str(props.get("node.name", ""))
        if not name:
            continue
        default_key = "default.audio.source" if kind == "input" else "default.audio.sink"
        out.append(
            Device(
                id=int(o.get("id", -1)),
                name=name,
                description=str(props.get("node.description") or props.get("node.nick") or name),
                kind=kind,
                virtual=mclass.endswith("/Virtual") or "device.api" not in props,
                own=name.startswith(OWN_PREFIX),
                form_factor=props.get("device.form-factor"),
                default=defaults.get(default_key) == name,
            )
        )
    return sorted(out, key=lambda d: (d.kind, not d.default, d.description.lower()))


def list_devices() -> list[Device]:
    return parse(_dump())


def defaults(devices: list[Device]) -> dict[str, str | None]:
    return {
        "input": next((d.name for d in devices if d.kind == "input" and d.default), None),
        "output": next((d.name for d in devices if d.kind == "output" and d.default), None),
    }


def check_route(
    devices: list[Device], input_name: str | None, monitor_name: str | None
) -> list[str]:
    """Problems that would cause a loop or feedback; empty list = fine."""
    problems = []
    by_name = {d.name: d for d in devices}
    if input_name and input_name.startswith(OWN_PREFIX):
        problems.append(
            "the input cannot be aivoice's own virtual microphone (it would feed back into itself)"
        )
    if input_name and input_name not in by_name:
        problems.append(f"input device {input_name!r} is not present")
    if monitor_name:
        m = by_name.get(monitor_name)
        if m is None:
            problems.append(f"monitor device {monitor_name!r} is not present")
        elif m.own:
            problems.append("the monitor output cannot be aivoice's own sink")
    return problems


def monitor_warning(devices: list[Device], monitor_name: str | None) -> str | None:
    m = next((d for d in devices if d.name == monitor_name), None)
    if m is None:
        return None
    looks_like_headphones = m.form_factor in ("headphone", "headset") or any(
        w in m.description.lower() for w in ("headphone", "headset", "earphone")
    )
    if not looks_like_headphones:
        return "monitoring through speakers can feed back into the microphone; use headphones"
    return None
