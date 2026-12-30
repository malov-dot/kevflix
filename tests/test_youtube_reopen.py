"""Offline YouTube handoff recovery with a simulated Chrome connection."""
import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

from relay.youtube_host import YouTubeHost


class Reopen(unittest.TestCase):
    def host(self, count, age=25):
        host = YouTubeHost(clock=lambda: 50, session_count=count)
        host._proc = Mock(pid=1)
        host._proc.poll.return_value = None
        host.state, host._loop = 'running', object()
        host._call = lambda coro, timeout: asyncio.run(coro)
        host._cdp = Mock(send=AsyncMock())
        host._navigated('https://www.youtube.com/tv#/watch?v=abcDEF12345')
        host._handoff_since = 50-age
        return host

    def test_expired_unclaimed_pick_unblocks_next_pick(self):
        host = self.host(lambda: 0)
        self.assertEqual(host.open()['play_seq'], 1)
        self.assertFalse(host.status()['handoff'])
        host._cdp.send.assert_any_await('Network.setBlockedURLs', {'urls': []})
        host._navigated('https://www.youtube.com/tv#/watch?v=abcDEF12346')
        self.assertEqual(host.status()['play']['seq'], 2)

    def test_active_recent_unknown_and_racing_sessions_are_untouched(self):
        for host in (self.host(None), self.host(lambda: 1), self.host(lambda: 0, age=19),
                     self.host(Mock(side_effect=[0, 1]))):
            host.open()
            self.assertTrue(host.status()['handoff'])
            host._cdp.send.assert_not_awaited()
        host = self.host(lambda: 0)
        host._clients = 1
        host.open()
        host._cdp.send.assert_not_awaited()
