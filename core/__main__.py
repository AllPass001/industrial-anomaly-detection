"""Entry point for the embedded workbench and the model subprocess."""

from pathlib import Path
import sys

import runtime_env

if len(sys.argv) > 1 and sys.argv[1] == "--model-worker":
    from model_worker import serve

    serve(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] == "demo")
else:
    from main import main

    sys.exit(main())
