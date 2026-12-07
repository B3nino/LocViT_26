import ctypes
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from lvt.core import read, retry_file_operation, write
from lvt.jobs import Jobs


class PreviewFileTests(unittest.TestCase):
    def test_atomic_json_retries_temporary_sharing_error(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/"preview.json"
            write(target,{"frame":1})
            replace=os.replace
            failures=[]
            def replacing(source,destination):
                if len(failures)<2:
                    failures.append(True)
                    raise PermissionError("sharing violation")
                replace(source,destination)
            with patch("lvt.core.os.replace",side_effect=replacing),patch("lvt.core.time.sleep"):
                write(target,{"frame":2})
            self.assertEqual(read(target),{"frame":2})
            self.assertFalse(list(Path(folder).glob("*.tmp")))

    def test_permanent_denial_is_bounded_and_original_json_survives(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/"preview.json"
            write(target,{"frame":1})
            with patch("lvt.core.os.replace",side_effect=PermissionError("denied")) as replacing:
                with patch("lvt.core.time.sleep"):
                    with self.assertRaises(PermissionError):write(target,{"frame":2})
            self.assertEqual(replacing.call_count,8)
            self.assertEqual(read(target),{"frame":1})
            self.assertFalse(list(Path(folder).glob("*.tmp")))

    def test_jpeg_cleanup_retries_permission_error(self):
        operation=unittest.mock.Mock(side_effect=[PermissionError("locked"),None])
        with patch("lvt.core.time.sleep"):
            retry_file_operation(operation,missing_ok=True)
        self.assertEqual(operation.call_count,2)

    def test_jobs_list_excludes_preview_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            jobs=Jobs(folder)
            write(jobs.folder/"example.json",{"id":"example","action":"live_test","status":"completed"})
            write(jobs.folder/"example.preview.json",{"job_id":"example","frame":20})
            self.assertEqual([job["id"] for job in jobs.list()],["example"])

    @unittest.skipUnless(os.name=="nt","Windows file-sharing regression")
    def test_real_windows_handle_lock_releases_during_write_retry(self):
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,
                                    ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        kernel.CreateFileW.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/"preview.json"
            write(target,{"frame":1})
            handle=kernel.CreateFileW(str(target),0x80000000,1,None,3,0,None)
            self.assertNotEqual(handle,ctypes.c_void_p(-1).value)
            timer=threading.Timer(.06,lambda:kernel.CloseHandle(handle))
            timer.start()
            try:
                write(target,{"frame":2})
                self.assertEqual(read(target),{"frame":2})
            finally:timer.join()


if __name__=="__main__":unittest.main()
