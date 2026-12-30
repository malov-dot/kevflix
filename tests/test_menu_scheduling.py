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

    def test_only_server_task_runs_normal(self):
        with tempfile.TemporaryDirectory() as d:
            python = Path(d) / '.venv' / 'Scripts' / 'pythonw.exe'
            python.parent.mkdir(parents=True)
            python.touch()
            tasks = startup_tasks.definitions(d, user='test')
            self.assertEqual([ET.fromstring(xml).find('.//{*}Priority').text for _, xml in tasks], ['5', '7'])
