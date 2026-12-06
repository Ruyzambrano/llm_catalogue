"""The package reports its quiet failure modes on the ``llm_catalogue``
logger. These tests pin the records a caller would act on -- a refresh that
failed, entries that were skipped -- not the exact wording."""
import json
import logging
import urllib.error

import llm_catalogue
from llm_catalogue import catalogue
from llm_catalogue.catalogue import Catalog, parse_registry
from llm_catalogue.models import Vendor


def test_package_installs_a_null_handler():
    # A library must not emit to stderr on its own, nor print
    # "no handlers could be found" when the app configures nothing.
    handlers = logging.getLogger(llm_catalogue.__name__).handlers
    assert any(isinstance(h, logging.NullHandler) for h in handlers)


def test_failed_refresh_is_logged_as_a_warning(caplog, monkeypatch, tmp_path):
    monkeypatch.setattr(catalogue, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(catalogue, "CACHE_FILE", tmp_path / "registry.json")
    catalog = Catalog()

    def boom(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(catalogue.urllib.request, "urlopen", boom)

    with caplog.at_level(logging.WARNING, logger="llm_catalogue"):
        assert catalog.refresh(force=True) is False

    # refresh() returns False rather than raising, so the log is the only
    # place the reason surfaces.
    assert any(r.levelno == logging.WARNING and "URLError" in r.getMessage() for r in caplog.records)


def test_empty_remote_registry_is_logged_and_not_cached(caplog, monkeypatch, tmp_path):
    monkeypatch.setattr(catalogue, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(catalogue, "CACHE_FILE", tmp_path / "registry.json")
    catalog = Catalog()

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self):
            return json.dumps({"updated_at": "2099-01-01", "models": []}).encode("utf-8")

    monkeypatch.setattr(catalogue.urllib.request, "urlopen", lambda *a, **k: FakeResponse())

    with caplog.at_level(logging.WARNING, logger="llm_catalogue"):
        assert catalog.refresh(force=True) is False

    assert any("no usable models" in r.getMessage() for r in caplog.records)
    assert not (tmp_path / "registry.json").exists()


def test_skipped_entries_are_logged(caplog):
    data = {"models": [{"id": "good"}, {"not": "a model"}, "nonsense"]}

    with caplog.at_level(logging.DEBUG, logger="llm_catalogue"):
        parsed = parse_registry(data)

    assert len(parsed.models) == 1
    assert len(parsed.errors) == 2
    messages = [r.getMessage() for r in caplog.records]
    assert any(r.levelno == logging.WARNING and "Skipped 2 of 3" in m
               for r, m in zip(caplog.records, messages))
    assert any("models[1]" in m for m in messages)


def test_unknown_vendor_from_data_is_logged_at_debug(caplog):
    with caplog.at_level(logging.DEBUG, logger="llm_catalogue"):
        Vendor("a-provider-from-the-future")

    assert any("a-provider-from-the-future" in r.getMessage() for r in caplog.records)


def test_library_is_silent_without_configuration(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(catalogue, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(catalogue, "CACHE_FILE", tmp_path / "registry.json")

    def boom(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(catalogue.urllib.request, "urlopen", boom)
    Catalog().refresh(force=True)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
