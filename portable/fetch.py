"""Optional maintainer step. Download only pinned CPython and CPU wheels. No installation."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .versions import verify

PYTHON = "https://www.python.org/ftp/python/3.14.3/python-3.14.3-embed-amd64.zip"
CPU = "https://download.pytorch.org/whl/cpu"
PYPI = "https://pypi.org/simple"


def fetch(cache):
    if sys.platform != "win32" or sys.version_info[:2] != (3, 14) or sys.maxsize < 2**32:
        raise RuntimeError("Build with 64-bit Windows CPython 3.14")
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    lock = Path(__file__).with_name("windows-x64.sha256")
    requests = {CPU: [], PYPI: []}
    with TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        pending = {}
        for line in lock.read_text("ascii").splitlines():
            value, name = line.split("  ")
            python = name.endswith(".zip")
            target = cache / ("vendor" if python else "wheels") / name
            if target.is_file():
                verify(target, value)
                continue
            pending[name] = value, target
            if python:
                if name != PYTHON.split("/")[-1]:
                    raise ValueError("Unknown CPython package")
                with urlopen(PYTHON, timeout=120) as src, (work / name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                package, version, _ = name.split("-", 2)
                index = CPU if package == "torch" else PYPI
                requests[index].append(f"{package}=={version} --hash=sha256:{value}")
        for index, lines in requests.items():
            if lines:
                requirements = work / "requirements.txt"
                requirements.write_text("\n".join(lines) + "\n", encoding="ascii")
                subprocess.run([sys.executable, "-B", "-m", "pip", "download", "--disable-pip-version-check",
                                "--no-deps", "--require-hashes", "--only-binary=:all:", "--index-url", index,
                                "--dest", work, "--timeout", "120", "-r", requirements], check=True)
        for name, (value, target) in pending.items():
            verify(work / name, value)
            target.parent.mkdir(parents=True, exist_ok=True)
            with (work / name).open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    print("Verified CPython and 18 Windows wheels. No packages installed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    fetch(parser.parse_args().cache)
