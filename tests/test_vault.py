"""A credential that cannot be saved or opened says why, and is never lost."""

import os
import sys

import pytest
from bratan_ai.errors import AppError
from bratan_ai.vault import Vault

KEY = "sk-" + "x" * 40


def test_a_plain_text_file_that_holds_no_key_is_kept(tmp_path, caplog):
    legacy = tmp_path / "openai.key"
    legacy.write_text("not a key")
    assert not Vault(tmp_path).exists() and legacy.read_text() == "not a key"
    assert "kept as it is: Enter an OpenAI API key." in caplog.text


def test_a_key_has_no_whitespace(tmp_path):
    with pytest.raises(AppError, match="Remove whitespace"):
        Vault(tmp_path).save(KEY + " " + KEY)


def test_without_the_encryption_library_a_saved_key_is_not_called_damaged(tmp_path, monkeypatch):
    vault = Vault(tmp_path)
    vault.save(KEY)
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.ciphers.aead", None)
    with pytest.raises(AppError, match="encryption dependency is unavailable"):
        vault.read()


def test_a_master_key_that_appears_meanwhile_is_used(tmp_path, monkeypatch):
    vault, create = Vault(tmp_path), os.open

    def after_another_saver(path, *args, **kwargs):
        if path == vault.master:
            vault.master.write_bytes(b"m" * 32)
        return create(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", after_another_saver)
    vault.save(KEY)
    assert vault.read() == KEY and vault.master.read_bytes() == b"m" * 32
