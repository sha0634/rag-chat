"""Launch the app, asking for the API key in the terminal if it isn't set.

Usage: python run.py
The key is typed hidden, kept only in this process's memory, and never saved
to disk or shell history.
"""

import getpass
import os
import subprocess
import sys
from pathlib import Path

if not os.environ.get("ANTHROPIC_API_KEY"):
    key = getpass.getpass("Anthropic API key (input hidden): ").strip()
    if not key:
        sys.exit("No API key entered.")
    os.environ["ANTHROPIC_API_KEY"] = key

app = Path(__file__).parent / "app.py"
sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), *sys.argv[1:]]))
