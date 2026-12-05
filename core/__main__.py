"""Entry point for the embedded workbench and the model subprocess."""

from pathlib import Path
import sys

import runtime_env

if len(sys.argv) > 1 and sys.argv[1] == "--model-worker":
    from model_worker import serve

    artifact = Path(sys.argv[6]) if len(sys.argv) > 6 else None
    serve(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] == "demo", artifact)
else:
    from main import main

    sys.exit(main())
