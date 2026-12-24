"""Download SQuAD v1.1 (Rajpurkar et al., 2016; CC BY-SA 4.0) into data/, from the SQuAD-explorer repository on GitHub."""
import shutil
import subprocess
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if not all((DATA / f"{s}-v1.1.json").exists() for s in ("train", "dev")):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/rajpurkar/SQuAD-explorer", tmp], check=True)
            for s in ("train", "dev"):
                shutil.copy(Path(tmp) / f"dataset/{s}-v1.1.json", DATA / f"{s}-v1.1.json")
                print("saved", DATA / f"{s}-v1.1.json")
