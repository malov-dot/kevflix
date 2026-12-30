import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from relay import startup_tasks
from relay.youtube_host import YouTubeHost


class MenuScheduling(unittest.TestCase):
    def test_active_menu_without_movie_is_busy(self):
        now = [0.]
        host = YouTubeHost(clock=lambda: now[0])
        self.assertFalse(host.menu_busy())
        host.state = 'starting'
        self.assertTrue(host.menu_busy())
        host.state = 'running'
        host.touch()
        self.assertTrue(host.menu_busy())
        now[0] += 300.
        self.assertFalse(host.menu_busy())
        host.client_enter()
        now[0] += 300.
        self.assertTrue(host.menu_busy())
        host.client_leave()
        self.assertTrue(host.menu_busy())
        now[0] += 300.
        self.assertFalse(host.menu_busy())

    @unittest.skipUnless(os.name == 'nt', 'Windows Job Object')
    def test_menu_priority_after_actual_job_assignment(self):
        import ctypes
        from relay.youtube_host import launch_chrome
        # Test what Windows actually applies. A Job Object can silently
        # override the launch flags of every process in its browser tree.
        child = launch_chrome([sys.executable, '-I', '-c', 'import time;time.sleep(30)'])
        try:
            self.assertTrue(child.job)
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]
            priority = kernel.GetPriorityClass(int(child.popen._handle))
            self.assertEqual(priority, subprocess.NORMAL_PRIORITY_CLASS)
        finally:
            child.kill_tree()
            child.popen.wait(timeout=5)

    def test_only_server_task_runs_normal(self):
        with tempfile.TemporaryDirectory() as d:
            python = Path(d) / '.venv' / 'Scripts' / 'pythonw.exe'
            python.parent.mkdir(parents=True)
            python.touch()
            tasks = startup_tasks.definitions(d, user='test')
            self.assertEqual([ET.fromstring(xml).find('.//{*}Priority').text for _, xml in tasks], ['5', '7'])
