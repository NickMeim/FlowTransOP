"""File identity and fresh-output checks for frozen benchmark inputs."""
import hashlib
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_output(path, protected_files=()):
    """Never reuse an output path, including an existing empty directory."""
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError("Output must be a NEW directory; refusing existing path: {}".format(path))
    for source in protected_files:
        if path.resolve() == Path(source).resolve():
            raise ValueError("Output may not replace an input: {}".format(path))
    path.mkdir(parents=True, exist_ok=False)
    return path
