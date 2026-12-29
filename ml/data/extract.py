"""Safely extract the official .tar.gz to a NEW directory."""
import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile


def extract_archive(archive: Path, destination: Path):
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".extract-", dir=destination.parent))
    try:
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported archive member: {member.name}")
                tar.extract(member, temp, filter="data")
        temp.rename(destination)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, default=Path("data/raw/breakhis"))
    args = parser.parse_args()
    extract_archive(args.archive, args.destination)
    print(f"Extracted to {args.destination}")


if __name__ == "__main__":
    main()
