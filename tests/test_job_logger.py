"""Transient status-file locks must not discard a running computation."""
import importlib.util
import json
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('job_logger',
    Path(__file__).resolve().parents[1]/'paper/scripts/replication_job_logger.py')
logger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logger)


def test_atomic_status_retries_transient_windows_lock(tmp_path, monkeypatch):
    target = tmp_path/'status.json'
    target.write_text('{"state":"running"}', encoding='utf-8')
    original_replace = logger.os.replace
    attempts = []
    def replace(source, destination):
        attempts.append(True)
        if len(attempts) < 3: raise PermissionError('transient Windows reader')
        original_replace(source, destination)
    monkeypatch.setattr(logger.os, 'replace', replace)
    monkeypatch.setattr(logger.time, 'sleep', lambda delay: None)
    logger.atomic_json(target, {'state': 'completed'})
    assert len(attempts) == 3
    assert json.loads(target.read_text())['state'] == 'completed'


def test_persistent_lock_retains_old_status_and_flushed_new_status(tmp_path, monkeypatch):
    target = tmp_path/'status.json'
    target.write_text('{"state":"running"}', encoding='utf-8')
    attempts = []
    def blocked(*args):
        attempts.append(True)
        raise PermissionError('persistent lock')
    monkeypatch.setattr(logger.os, 'replace', blocked)
    monkeypatch.setattr(logger.time, 'sleep', lambda delay: None)
    with pytest.raises(PermissionError): logger.atomic_json(target, {'state': 'completed'})
    assert len(attempts) == 8
    assert json.loads(target.read_text())['state'] == 'running'
    assert json.loads(target.with_suffix('.json.tmp').read_text())['state'] == 'completed'
