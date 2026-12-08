"""Replace machine-specific directories in copied run records with placeholders.

Usage: ``python sanitize_paths.py <data-dir> <out-dir> <files...>``; ``<data-dir>``
becomes ``$SCIFACT_DIR`` and ``<out-dir>`` becomes ``$OUT_DIR``.
"""

import sys
from pathlib import Path

data_dir, out_dir, *files = sys.argv[1:]
for name in files:
    path = Path(name)
    text = path.read_text().replace(data_dir, "$SCIFACT_DIR").replace(out_dir, "$OUT_DIR")
    path.write_text(text)
