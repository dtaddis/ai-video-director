from datetime import datetime

import pytest

from avd.dates import parse_container, parse_exif, parse_filename, resolve_date


@pytest.mark.parametrize("name, when, precise, whatsapp", [
    ("IMG-20260704-WA0012.jpg", datetime(2026, 7, 4), False, True),
    ("VID-20251225-WA0003.mp4", datetime(2025, 12, 25), False, True),
    ("WhatsApp Image 2026-07-04 at 15.30.12.jpeg", datetime(2026, 7, 4, 15, 30, 12), True, True),
    ("WhatsApp Video 2026-07-04 at 3.05.09 PM.mp4", datetime(2026, 7, 4, 15, 5, 9), True, True),
    ("20260328_101502.mp4", datetime(2026, 3, 28, 10, 15, 2), True, False),
    ("PXL_20260704_153012345.mp4", datetime(2026, 7, 4, 15, 30, 12), True, False),
    ("IMG_20260824_090000_1.jpg", datetime(2026, 8, 24, 9, 0, 0), True, False),
    ("Screenshot_2026-01-02-03-04-05.png", datetime(2026, 1, 2, 3, 4, 5), True, False),
    ("holiday 2026-08-01.jpg", datetime(2026, 8, 1), False, False),
])
def test_parse_filename(name, when, precise, whatsapp):
    nd = parse_filename(name)
    assert nd is not None
    assert (nd.when, nd.precise, nd.whatsapp) == (when, precise, whatsapp)


@pytest.mark.parametrize("name", ["DSC_0042.JPG", "IMG_1234.HEIC", "20269999_000000.mp4", "clip-12345678.mov"])
def test_parse_filename_rejects(name):
    assert parse_filename(name) is None


def test_parse_embedded():
    assert parse_exif("2026:07:04 15:30:12") == datetime(2026, 7, 4, 15, 30, 12)
    assert parse_exif("0000:00:00 00:00:00") is None
    assert parse_container("2026-07-04T15:30:12+0100", utc=False) == datetime(2026, 7, 4, 15, 30, 12)
    assert parse_container("1904-01-01T00:00:00.000000Z", utc=True) is None
    assert parse_container("2026-07-04T14:30:12.000000Z", utc=True) is not None


def test_resolve_date_priority():
    embedded = datetime(2026, 7, 4, 9, 0, 0)
    mtime = datetime(2026, 11, 1).timestamp()
    # Embedded metadata beats a plain filename date.
    assert resolve_date("20260101_000000.jpg", embedded, "exif", mtime) == (embedded, "exif")
    # A WhatsApp filename beats embedded metadata from another day (the re-encode date).
    when, src = resolve_date("VID-20260601-WA0005.mp4", embedded, "container", mtime)
    assert (when.date(), src) == (datetime(2026, 6, 1).date(), "filename")
    # ...but keeps the embedded time when it is the same day.
    assert resolve_date("VID-20260704-WA0005.mp4", embedded, "container", mtime) == (embedded, "container")
    # Nothing to go on: fall back to the file's modified time.
    assert resolve_date("DSC_0042.JPG", None, None, mtime) == (datetime(2026, 11, 1), "mtime")
