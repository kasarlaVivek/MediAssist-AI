"""Local synthetic-only CLI; input/output are explicit, outputs are never overwritten."""
import argparse
import json
from pathlib import Path
from pydantic import ValidationError
from .service import prepare_case, confirm_case


def read_json(path):
    with Path(path).open("rb") as f:
        raw = f.read(131073)
    if len(raw) > 131072:
        raise ValueError("Input exceeds 128 KiB.")
    return json.loads(raw)


def save_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--input", required=True)
    a.add_argument("--output", required=True)
    b = sub.add_parser("confirm")
    b.add_argument("--draft", required=True)
    b.add_argument("--review", required=True)
    b.add_argument("--output", required=True)
    args = p.parse_args()
    try:
        result = prepare_case(read_json(args.input)) if args.command == "prepare" else (
            confirm_case(read_json(args.draft), read_json(args.review)))
        save_json(args.output, result)
    except ValidationError as exc:
        # Do not dump source text into logs.
        p.exit(2, "Validation failed: " + "; ".join(
            ".".join(map(str, e["loc"])) + ": " + e["type"] for e in exc.errors(include_input=False)) + "\n")
    except (OSError, ValueError, TypeError) as exc:
        p.exit(2, f"Input/review error ({type(exc).__name__}); check file paths, schema and review binding.\n")
    print(f"Saved {args.output}; status={result['status']}")


if __name__ == "__main__":
    main()
