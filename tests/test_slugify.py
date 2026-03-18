"""Tests for src.slugify: slug generation."""
from src.slugify import slugify, tag_to_slug


class TestSlugify:
    def test_basic(self):
        assert slugify("rear spoiler") == "rear-spoiler"

    def test_mixed_case(self):
        assert slugify("3D Model") == "3d-model"

    def test_hyphens_preserved(self):
        assert slugify("4k ultra-hd") == "4k-ultra-hd"

    def test_empty(self):
        assert slugify("") == ""

    def test_special_chars_removed(self):
        assert slugify("hello! @world#") == "hello-world"

    def test_multiple_spaces(self):
        assert slugify("hello   world") == "hello-world"

    def test_unicode_normalized(self):
        result = slugify("café résumé")
        assert "-" in result  # spaces become hyphens
        assert result.isascii() or "e" in result  # NFKD normalization

    def test_leading_trailing_hyphens_stripped(self):
        assert slugify("-hello-") == "hello"

    def test_consecutive_hyphens_collapsed(self):
        assert slugify("hello---world") == "hello-world"


class TestTagToSlug:
    def test_delegates_to_slugify(self):
        assert tag_to_slug("anime character") == "anime-character"
        assert tag_to_slug("3D Model") == "3d-model"
