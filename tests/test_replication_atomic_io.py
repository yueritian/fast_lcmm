"""Transient file locks must not discard logs or interrupt a healthy child."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'replication'))
import atomic_io


class AtomicIOTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'replication_results';base.mkdir(exist_ok=True)
        self.out=Path(tempfile.mkdtemp(prefix='atomic_io_test_',dir=base))

    def test_transient_replace_error_is_retried(self):
        path=self.out/'status.json';path.write_text('{"old":true}')
        real_replace=os.replace
        calls=[]
        def replace(a,b):
            calls.append(1)
            if len(calls)<3:raise PermissionError('fabricated transient sharing violation')
            return real_replace(a,b)
        with patch.object(atomic_io.os,'replace',side_effect=replace):
            atomic_io.atomic_json(path,{'new':True},retry_interval_sec=.001)
        self.assertEqual(json.loads(path.read_text()),{'new':True})
        self.assertEqual(len(calls),3)

    def test_persistent_failure_preserves_old_record_and_new_partial(self):
        path=self.out/'status.json';path.write_text('{"old":true}')
        with patch.object(atomic_io.os,'replace',side_effect=PermissionError('fabricated permanent failure')):
            with self.assertRaises(PermissionError):
                atomic_io.atomic_json(path,{'new':True},max_wait_sec=.02,retry_interval_sec=.005)
        self.assertEqual(json.loads(path.read_text()),{'old':True})
        partials=list(self.out.glob('status.json.*.partial'))
        self.assertEqual(len(partials),1)
        self.assertEqual(json.loads(partials[0].read_text()),{'new':True})

    def test_standalone_copy_is_byte_identical(self):
        self.assertEqual((ROOT/'replication/atomic_io.py').read_bytes(),
            (ROOT/'validation/benchmarks/sicdb_raw_pipeline/atomic_io.py').read_bytes())

    @unittest.skipUnless(os.name=='nt','Windows sharing semantics')
    def test_real_windows_read_lock_recovers(self):
        path=self.out/'status.json';path.write_text('{"old":true}')
        reader=path.open('r')
        timer=threading.Timer(.15,reader.close);timer.start()
        try:atomic_io.atomic_json(path,{'new':True},max_wait_sec=2,retry_interval_sec=.01)
        finally:timer.join()
        self.assertEqual(json.loads(path.read_text()),{'new':True})

    def test_supervisor_keeps_child_and_final_status_with_live_reader(self):
        job='fabricated_child';status=self.out/'jobs'/job/'status.json'
        def read_while_running():
            deadline=time.monotonic()+5
            while not status.exists() and time.monotonic()<deadline:time.sleep(.005)
            if status.exists():
                with status.open('r',encoding='utf-8') as reader:
                    reader.read();time.sleep(.15)
        thread=threading.Thread(target=read_while_running);thread.start()
        command=[sys.executable,str(ROOT/'replication/logged_job.py'),'--out',str(self.out),
            '--job',job,'--timeout','5','--max-rss-gib','.25','--sample-seconds','.02','--',
            sys.executable,'-c','import time\nprint("FABRICATED_CHILD_OK",flush=True)\ntime.sleep(.3)']
        result=subprocess.run(command,capture_output=True,text=True,timeout=10)
        thread.join(timeout=2)
        self.assertEqual(result.returncode,0,result.stderr)
        final=json.loads((status.parent/'final_status.json').read_text(encoding='utf-8'))
        self.assertEqual(final['state'],'completed')
        self.assertIn('FABRICATED_CHILD_OK',(status.parent/'stdout.log').read_text())


if __name__=='__main__':unittest.main()
