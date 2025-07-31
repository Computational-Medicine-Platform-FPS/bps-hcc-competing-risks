"""
Data directory path
"""

from os import getenv

from dotenv import load_dotenv

load_dotenv()
remote_user = getenv("REMOTE_USER")
remote_host = getenv("REMOTE_HOST")
remote_data_dir = getenv("REMOTE_DATA_DIR")
