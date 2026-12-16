"""Offline checks for the TV library poster route. Run with unittest discover."""
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch

from relay.plex_browse import PlexBrowse
from relay.tv import TVService


class LibraryPosters(unittest.TestCase):
    def setUp(self):
        self.tv = object.__new__(TVService)
        self.tv.plex = MagicMock(headers={})
        self.tv.config = {"plex": {"url": "http://plex.invalid"}}
        self.tv.catalog = PlexBrowse(self.tv.plex)
        self.item = {"ratingKey": "42", "thumb": "/library/metadata/42/thumb/1"}
        self.tv.plex.entries.return_value = [self.item]
        self.tv.plex.metadata.return_value = self.item

    def image(self, content):
        response = self.tv.plex.opener.open.return_value.__enter__.return_value
        response.headers.get_content_type.return_value = "image/jpeg"
        response.read.return_value = content

    def test_page_and_continue_avoid_per_card_metadata(self):
        self.image(b"small")
        for source in ("page", "continuing"):
            self.tv.catalog = PlexBrowse(self.tv.plex)
            with patch.object(self.tv.catalog, "parameters", return_value=("/library", {}, {})):
                self.tv.plex.call.return_value = {"MediaContainer": {"size": 1}}
                getattr(self.tv.catalog, source)("1")
            self.assertEqual(self.tv.plex_poster("42", grid=True), (b"small", "image/jpeg"))
            self.tv.plex.metadata.assert_not_called()

    def test_expired_and_invalid_paths(self):
        with patch("relay.plex_browse.time.monotonic", return_value=0):
            self.tv.catalog.listed_item(self.item)
        with patch("relay.plex_browse.time.monotonic", return_value=301):
            self.assertEqual(self.tv.catalog.poster_path("42"), self.item["thumb"])
        self.tv.plex.metadata.assert_called_once_with("42")
        self.tv.catalog.listed_item(dict(self.item, thumb="/not-a-poster"))
        with self.assertRaises(ValueError):
            self.tv.plex_poster("42", grid=True)
        self.tv.plex.opener.open.assert_not_called()

    def test_grid_thumbnail_and_full_image(self):
        from PIL import Image
        fixture = BytesIO()
        Image.effect_noise((1200, 1800), 35).save(fixture, "JPEG", quality=90)
        data = fixture.getvalue()
        self.image(data)
        self.assertEqual(self.tv.plex_poster("42")[0], data)
        thumb, kind = self.tv.plex_poster("42", grid=True)
        self.assertEqual(kind, "image/jpeg")
        self.assertLess(len(thumb), len(data))
        with Image.open(BytesIO(thumb)) as image:
            self.assertEqual(image.size, (400, 600))
        with patch.dict("sys.modules", {"PIL": None}):
            self.assertEqual(self.tv.plex_poster("42", grid=True)[0], data)
