import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "app/dashboard.py"],
        cwd=str(root),
        env=env,
    )
