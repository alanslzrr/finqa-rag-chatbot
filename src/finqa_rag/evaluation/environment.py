"""Versions and hardware recorded with every result."""

import platform
import subprocess
from importlib.metadata import version


def _macos_value(name: str) -> str | None:
    try:
        output = subprocess.run(  # noqa: S603
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return output.stdout.strip()


def describe() -> dict[str, str]:
    """Machine and library versions; contains no user, host name or path."""
    machine = platform.processor() or platform.machine()
    memory = None
    if platform.system() == "Darwin":
        machine = _macos_value("machdep.cpu.brand_string") or machine
        memory = _macos_value("hw.memsize")
    details = {
        "machine": machine,
        "system": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    if memory:
        details["memory"] = f"{int(memory) / 2**30:.0f} GB"
    for package in ("torch", "sentence-transformers", "transformers", "bm25s", "numpy"):
        details[package] = version(package)
    return details
