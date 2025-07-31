"""This script contains functions that help with syncing files."""

import os
import subprocess
import sys

from src.utils.datasets import remote_data_dir, remote_host, remote_user


def get_sync_paths(
    folder_path: str,
    remote: bool,
) -> str:
    """Generates the source and destination strings for sync_folder.

    Parameters
    ----------
    folder_path : str
        path to the folder
    remote : bool
        If true, return the path trailing the location in the remote machine
        using the environmental variables REMOTE_USER, REMOTE_HOST and REMOTE_DATA_DIR.
        E.g.: "$REMOTE_USER"@"$REMOTE_HOST":"$REMOTE_DATA_DIR""$folder_path"

    Returns
    -------
    list[str, str]
        _description_
    """
    if remote:
        return f"{remote_user}@{remote_host}:{remote_data_dir}{folder_path}"
    else:
        return f"{os.path.abspath(folder_path)}/"


def sync_folder(source: str, destination: str) -> bool:
    """
    Synchronize two folders, local or remote.

    Parameters
    ----------
    input_dir: str
        Source directory. Can be a local path or a remote.
    output_dir: str
        destination directory. Can be a local path or a remote.

    Returns:
        bool: True if successful, False otherwise
    """

    print(f"\n==> Retrieving data from {source}")
    print(f"    Destination: {destination}")

    # Construct rsync command
    rsync_cmd = [
        "rsync",
        "-rltvz",  # recursive, copy symlinks, preserve mod times, verbose, compress
        "--progress",  # show progress
        source,
        destination,
    ]

    try:
        # Run rsync command
        _result = subprocess.run(
            rsync_cmd,
            check=True,
            capture_output=False,  # Let rsync output show in real-time
            text=True,
        )
        print(f"✓ Successfully transferred data from {source}")
        return True

    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to transfer data from {source}", file=sys.stderr)
        print(f"    rsync exit code: {e.returncode}", file=sys.stderr)
        if e.returncode == 11:
            print("   rsync error: error in file IO (code 11", file=sys.stderr)
            print(
                "   (!) Do the source and destination folder exists?", file=sys.stderr
            )
        raise e
    except Exception as e:
        print(f"✗ Unexpected error during transfer: {e}", file=sys.stderr)
        raise e
