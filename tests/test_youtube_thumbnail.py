import unittest
from http.client import HTTPResponse
from io import BytesIO
from unittest.mock import Mock, call, patch

from PIL import Image

from relay import youtube_thumbnail as art


VIDEO = "aBcD_1234-x"


def jpeg(width, height):
    stream = BytesIO()
    Image.new("RGB", (width, height)).save(stream, "JPEG")
    return stream.getvalue()


GOOD = jpeg(480, 360)


def response(body=GOOD, status=200, kind="image/jpeg", length=None):
    headers = (f"HTTP/1.1 {status} Test\r\nContent-Type: {kind}\r\n"
               "Location: https://example.org/bad.jpg\r\n"
               f"Content-Length: {len(body) if length is None else length}\r\n\r\n")
    sock = Mock()
    sock.makefile.return_value = BytesIO(headers.encode() + body)
    result = HTTPResponse(sock)
    result.begin()
    return result


class ThumbnailTests(unittest.TestCase):
    def setUp(self):
        self.connection = self.enterContext(patch.object(art, "HTTPSConnection"))
        self.conn = self.connection.return_value
        self.enterContext(patch.dict(art._CACHE, clear=True))

    def test_invalid_ids_never_open_a_connection(self):
        for value in (None, 123, "a" * 10, VIDEO + "X", VIDEO + "\n", "a" * 10 + "é",
                      "../" + "a" * 8, "https://example.org/" + VIDEO):
            with self.subTest(value=value), self.assertRaises(ValueError):
                art.get_thumbnail(value)
        self.connection.assert_not_called()

    def test_fixed_origin_maxres_first_and_cache(self):
        self.conn.getresponse.return_value = response(jpeg(1280, 720))
        data = art.get_thumbnail(VIDEO)
        self.assertEqual(data, jpeg(1280, 720))
        self.assertIs(art.get_thumbnail(VIDEO), data)
        self.connection.assert_called_once_with("i.ytimg.com", timeout=1.5)
        self.conn.request.assert_called_once_with("GET", f"/vi/{VIDEO}/maxresdefault.jpg",
                                                  headers={"Accept": "image/jpeg"})
        self.conn.close.assert_called_once()

    def test_missing_and_placeholder_fall_back_in_order(self):
        self.conn.getresponse.side_effect = [response(status=404), response(jpeg(120, 90)), response()]
        self.assertEqual(art.get_thumbnail(VIDEO), GOOD)
        self.assertEqual(self.conn.request.call_args_list, [
            call("GET", f"/vi/{VIDEO}/{size}.jpg", headers={"Accept": "image/jpeg"})
            for size in ("maxresdefault", "sddefault", "hqdefault")])

    def test_rejects_redirects_wrong_mime_and_corrupt_jpegs(self):
        self.conn.getresponse.side_effect = [response(status=302), response(kind="text/html"),
                                             response(b"\xff\xd8\xffbroken\xff\xd9")]
        with self.assertRaises(FileNotFoundError):
            art.get_thumbnail(VIDEO)
        self.assertEqual(self.conn.close.call_count, 3)
        self.assertTrue(all(args[0][0] == "i.ytimg.com" for args in self.connection.call_args_list))

    def test_rejects_excessive_size_and_short_body(self):
        large = response(length=art._MAX_BYTES + 1)
        large.read1 = Mock(side_effect=AssertionError("Oversized response read"))
        self.conn.getresponse.side_effect = [large, response(length=len(GOOD) + 1), response(jpeg(4100, 200))]
        with self.assertRaises(FileNotFoundError):
            art.get_thumbnail(VIDEO)

    def test_limits_download_even_without_content_length(self):
        stream = BytesIO(GOOD + bytes(art._MAX_BYTES))
        unknown = response()
        unknown.length = None
        unknown.read1 = stream.read
        self.conn.getresponse.side_effect = [unknown, response()]
        self.assertEqual(art.get_thumbnail(VIDEO), GOOD)
        self.assertEqual(stream.tell(), art._MAX_BYTES + 1)

    def test_deadline_and_short_negative_cache(self):
        with patch.object(art, "monotonic", return_value=0) as now:
            def timeout():
                now.return_value = 4
                raise TimeoutError()

            self.conn.getresponse.side_effect = timeout
            for _ in range(2):
                with self.assertRaises(FileNotFoundError):
                    art.get_thumbnail(VIDEO)
            self.conn.getresponse.assert_called_once()
            self.conn.getresponse.side_effect = None
            self.conn.getresponse.return_value = response()
            now.return_value = 20
            self.assertEqual(art.get_thumbnail(VIDEO), GOOD)

    def test_lru_cache_and_expiry(self):
        with patch.object(art, "_MAX_ENTRIES", 2), patch.object(art, "_download", return_value=GOOD) as fetch, \
                patch.object(art, "monotonic", return_value=0) as now:
            for key in "abac":
                art.get_thumbnail(key * 11)
            self.assertEqual(list(art._CACHE), ["a" * 11, "c" * 11])
            now.return_value = 3601
            art.get_thumbnail("a" * 11)
            self.assertEqual(fetch.call_count, 4)

    def test_busy_calls_fail_immediately_and_cleanup_on_failure(self):
        def during_fetch(_):
            with self.assertRaises(BlockingIOError):
                art.get_thumbnail(VIDEO)
            with patch.object(art, "_MAX_FETCHES", 1), self.assertRaises(BlockingIOError):
                art.get_thumbnail("b" * 11)
            raise RuntimeError("test failure")

        with patch.object(art, "_download", side_effect=during_fetch), self.assertRaises(RuntimeError):
            art.get_thumbnail(VIDEO)
        self.assertFalse(art._PENDING)


if __name__ == "__main__":
    unittest.main()
