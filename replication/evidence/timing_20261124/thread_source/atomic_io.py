"""Durable JSON replacement with bounded retries for transient Windows locks."""
import json
import os
from pathlib import Path
import time
import uuid


def atomic_json(path, value, max_wait_sec=5., retry_interval_sec=.05):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    deadline = time.monotonic()+max_wait_sec
    while True:
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                # Keep both the last published record and the new partial file.
                raise
            time.sleep(min(retry_interval_sec, remaining))
