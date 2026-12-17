"""Start the local Web workstation using the existing project environment."""
import argparse
import multiprocessing
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    if (PROJECT_ROOT / "pyproject.toml").exists():
        os.chdir(PROJECT_ROOT)
    import uvicorn
    parser = argparse.ArgumentParser(description="量化研究台 Web")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run("web_quant.backend.app:app", host="127.0.0.1", port=args.port, reload=args.reload,
                reload_dirs=[str(Path(__file__).parent / "backend")] if args.reload else None)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
