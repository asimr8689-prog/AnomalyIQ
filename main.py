"""Convenience entry point.

Usage:
    python main.py generate     # build the synthetic dataset
    python main.py train        # train/compare models and save artifacts
    python main.py serve        # run the FastAPI app with uvicorn
"""

from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"generate", "train", "serve"}:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]
    if command == "generate":
        from data.generate_dataset import main as generate_main

        generate_main()
    elif command == "train":
        from src.train import train_and_select_best

        train_and_select_best()
    elif command == "serve":
        import uvicorn

        uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
