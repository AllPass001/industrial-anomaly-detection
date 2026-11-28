"""Set up each Anaconda interpreter before loading native packages."""

import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
_prefix = Path(sys.prefix)
_dlls = [
    os.add_dll_directory(str(folder))
    for folder in (_prefix / "Library" / "bin", _prefix / "DLLs")
    if os.name == "nt" and folder.is_dir()
]
