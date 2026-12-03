"""
rsync from the data server, whose address comes from .env (REMOTE_USER,
REMOTE_HOST, REMOTE_DATA_DIR).
"""

import os
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()
remote_user = os.getenv("REMOTE_USER")
remote_host = os.getenv("REMOTE_HOST")
remote_data_dir = os.getenv("REMOTE_DATA_DIR")


def get_sync_paths(folder_path: str, remote: bool) -> str:
    """rsync address of folder_path: on the data server
    (user@host:REMOTE_DATA_DIR/folder_path) if remote, else the local absolute
    path with a trailing slash."""
    if remote:
        return f"{remote_user}@{remote_host}:{remote_data_dir}{folder_path}"
    return f"{os.path.abspath(folder_path)}/"


def sync_folder(source: str, destination: str) -> bool:
    """Copy source into destination with rsync; raises if rsync fails."""
    print(f"\n==> Retrieving data from {source}")
    print(f"    Destination: {destination}")

    rsync_cmd = ["rsync", "-rltvz", "--progress", source, destination]
    try:
        subprocess.run(rsync_cmd, check=True, capture_output=False, text=True)
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to transfer data from {source}", file=sys.stderr)
        print(f"    rsync exit code: {e.returncode}", file=sys.stderr)
        if e.returncode == 11:
            print(
                "    (!) Do the source and destination folders exist?", file=sys.stderr
            )
        raise
    print(f"✓ Successfully transferred data from {source}")
    return True
