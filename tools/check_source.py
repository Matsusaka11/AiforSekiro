"""Offline guardrails for the public Git tree. Standard library only, Python 3.11+."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import posixpath
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
# The only two binary files in the source download have been reviewed individually.
BINARY = {
    "examples/emma-features.npz": "ee9fa22060c552bbdb240b4807e8943043d7b654d54c5ed4f8ca0b4d38ca0561",
    "docs/media/windows-core.png": "6280cb6edb16ddc7ee220d31a88764d6633eb38fc6d750f50ca2dd7334a31ca5",
}
REPORTS = {"outputs/teacher-audit/20261226-context-size/README.md",
           "outputs/teacher-audit/20261229-current-frame/README.md"}
PRIVATE = {".build", "downloads", "video", ".venv", ".git", ".codex", ".agents", "prompt",
           "app", "runtime", "me3", "baseline", "sources", "AGENTS.md", "HANDOFF.md", "PORTABLE-R3"}
UNPUBLISHED = {".db", ".db3", ".sqlite", ".sqlite3", ".jsonl", ".log", ".whl", ".zip",
               ".7z", ".rar", ".mp4", ".mkv", ".jpg", ".jpeg", ".webp", ".gif", ".png",
               ".bin", ".exe", ".dll", ".dcx", ".bhd", ".bdt", ".index", ".emevd", ".npz", ".npy",
               ".pt", ".pth", ".onnx", ".key", ".p12", ".pfx", ".pem", ".bundle"}
PERSONAL = re.compile(r"(?i)(?:[a-z]:[\\/]+users[\\/]+[^\\/\s]+|/(?:Users|home)/[^/\s]+/)")
LINK = re.compile(r"\]\(([^()\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+)$", re.M)


def tracked():
    """Use Git's actual file list, including dotfiles. Never traverse player data."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode("utf-8")
    if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != ROOT:
        raise ValueError("Run in the checkout root, or use --archive on a fresh source ZIP.")
    return set(git("ls-files", "-z").split("\0")[:-1])


def review(name, root):
    path = root / name
    relative = PurePosixPath(name)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name
            or path.resolve() != path or not path.is_file()):
        return "missing file, link or unsafe path"
    if name in BINARY:
        return None if hashlib.sha256(path.read_bytes()).hexdigest() == BINARY[name] else "unreviewed binary"
    if (relative.parts[0].casefold() in {p.casefold() for p in PRIVATE}
            or relative.name.lower().startswith(".env")
            or relative.suffix.lower() in UNPUBLISHED
            or relative.parts[0].lower() == "outputs" and name not in REPORTS):
        return "local artifact"
    if path.stat().st_size > 5 * 1024**2:
        return "large file, review separately"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return "unreviewed binary or invalid UTF-8"
    if "\0" in text or PERSONAL.search(text):
        return "binary data or local user path"
    return None


def references(pages, files):
    """Validate the relative links and heading links used in our Markdown."""
    anchors = {name: {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                      for h in HEADING.findall(raw)} for name, raw in pages.items()}
    for name, raw in pages.items():
        for link in LINK.findall(raw):
            uri = urlsplit(link.strip("<>"))
            if uri.scheme or uri.netloc:
                if uri.scheme != "https":
                    yield f"{name}: use an https link or a repository path"
                continue
            target = (posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(uri.path)))
                      if uri.path else name)
            if target not in files and not any(p.startswith(target + "/") for p in files):
                yield f"{name}: missing {link}"
            elif uri.fragment and unquote(uri.fragment) not in anchors.get(target, set()):
                yield f"{name}: missing heading {link}"


def dependency_issues(root):
    def lines(name):
        for raw in (root / name).read_text(encoding="utf-8").splitlines():
            line = raw.partition("#")[0].strip()
            if line and not line.startswith("-r "):
                yield line

    hashes = {}
    for line in lines("portable/windows-x64.sha256"):
        value, filename = line.split("  ")
        if filename.endswith(".whl"):
            pkg, version, _ = filename.split("-", 2)
            pkg = pkg.lower().replace("_", "-")
            if pkg in hashes or not re.fullmatch("[0-9a-f]{64}", value):
                yield "duplicate package or invalid wheel hash: " + pkg
            hashes[pkg] = (version, value)
    if {p for p in hashes if p.startswith("opencv-")} != {"opencv-python"}:
        yield "the build must contain exactly one OpenCV distribution"
    for file in ("requirements.txt", "examples/requirements.txt", "training_mod/capture-requirements.txt"):
        seen = set()
        for line in lines(file):
            pin, _, digest = line.partition(" --hash=sha256:")
            name, version = pin.split("==")
            seen.add(name)
            actual, expected = hashes.get(name, ("", ""))
            if actual.split("+", 1)[0] != version:
                yield f"{file}: package version drift for {name}"
            if file.startswith("training_mod/") and digest != expected:
                yield f"{file}: hash differs for {name}"
        if file.startswith("training_mod/") and seen != {"numpy", "opencv-python", "windows-capture"}:
            yield "capture requires all three pinned wheels"
        if file == "examples/requirements.txt" and seen != {"numpy", "opencv-python"}:
            yield "check the minimal replay dependencies"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="check an unmodified source ZIP after extraction")
    args = parser.parse_args()
    files = ({p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() or p.is_symlink()}
             if args.archive else tracked())
    errors = []
    pages = {}
    for name in sorted(files):
        problem = review(name, ROOT)
        if problem:
            errors.append(f"{name}: {problem}")
        elif name.endswith(".md"):
            pages[name] = (ROOT / name).read_text(encoding="utf-8")
    if len({p.casefold() for p in files}) != len(files):
        errors.append("case-insensitive path collision")
    errors.extend(f"required file missing: {key}" for key in {*BINARY, "LICENSE", "NOTICE.md", "DATA_LICENSE.md"} - files)
    errors.extend(references(pages, files))
    errors.extend(dependency_issues(ROOT))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Reviewed {len(files)} files, {len(pages)} Markdown documents and Windows dependency pins.")


if __name__ == "__main__":
    main()
