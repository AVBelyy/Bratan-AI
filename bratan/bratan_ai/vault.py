"""Encrypt the installation's OpenAI key using a local master key and AES-GCM."""

import os
import tempfile
from pathlib import Path

from .errors import AppError

AAD = b"bratan:openai:v1"


class Vault:
    def __init__(self, directory: Path):
        self.directory = directory
        self.master = directory / "master.key"
        self.envelope = directory / "openai.enc"
        self.legacy = directory / "openai.key"

    @staticmethod
    def cipher(key):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as error:
            raise AppError("The credential encryption dependency is unavailable.", 503) from error
        return AESGCM(key)

    def read(self):
        try:
            if self.envelope.exists():
                data = self.envelope.read_bytes()
                return self.cipher(self.master.read_bytes()).decrypt(data[:12], data[12:], AAD).decode()
            if self.legacy.exists():
                key = self.legacy.read_text(encoding="utf-8").strip()
                self.save(key)
                return key
        except AppError:
            raise
        except Exception as error:
            raise AppError("The saved credential could not be opened. Restore or replace it.", 503) from error
        return ""

    def save(self, key: str):
        if not key.startswith("sk-") or not key.isascii() or not 20 <= len(key) <= 512:
            raise AppError("Enter an OpenAI API key.")
        if any(character.isspace() for character in key):
            raise AppError("Remove whitespace from the API key.")
        try:
            with self.master.open("rb") as handle:
                master = handle.read()
        except FileNotFoundError:
            try:
                fd = os.open(self.master, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                master = self.master.read_bytes()
            else:
                with os.fdopen(fd, "wb") as handle:
                    master = os.urandom(32)
                    handle.write(master)
                    handle.flush()
                    os.fsync(handle.fileno())
        nonce = os.urandom(12)
        encoded = nonce + self.cipher(master).encrypt(nonce, key.encode(), AAD)
        fd, temporary = tempfile.mkstemp(dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(encoded)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.envelope)
            self.legacy.unlink(missing_ok=True)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def clear(self):
        self.envelope.unlink(missing_ok=True)
        self.legacy.unlink(missing_ok=True)
