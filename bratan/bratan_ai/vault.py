"""Encrypt the installation's OpenAI keys using a local master key and AES-GCM."""

import logging
import os
import tempfile
from pathlib import Path

from .errors import AppError

LOGGER = logging.getLogger(__name__)


class Vault:
    """One encrypted credential. Every credential shares the installation's master key."""

    def __init__(self, directory: Path, name: str = "openai", *, prefix: str = "sk-",
                 label: str = "an OpenAI API key"):
        self.directory = directory
        self.master = directory / "master.key"
        self.envelope = directory / f"{name}.enc"
        self.aad = f"bratan:{name}:v1".encode()
        self.prefix, self.label = prefix, label
        # The first releases kept the key in plain text: encrypt it once and delete it.
        legacy = directory / f"{name}.key"
        if legacy.exists():
            try:
                self.save(legacy.read_text(encoding="utf-8").strip())
            except AppError as error:
                LOGGER.warning("A plain-text credential was kept as it is: %s", error)
            else:
                legacy.unlink()

    @staticmethod
    def cipher(key):
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as error:
            raise AppError("The credential encryption dependency is unavailable.", 503) from error
        return AESGCM(key)

    def exists(self) -> bool:
        return self.envelope.exists()

    def read(self):
        if not self.envelope.exists():
            return ""
        try:
            data = self.envelope.read_bytes()
            cipher = self.cipher(self.master.read_bytes())
            return cipher.decrypt(data[:12], data[12:], self.aad).decode()
        except AppError:
            raise
        except Exception as error:
            raise AppError(
                "The saved credential could not be opened. Restore or replace it.", 503
            ) from error

    def check(self, key: str) -> None:
        """Reject what cannot be this credential before anything sends or stores it."""
        if not key.startswith(self.prefix) or not key.isascii() or not 20 <= len(key) <= 512:
            raise AppError(f"Enter {self.label}.")
        if any(character.isspace() for character in key):
            raise AppError("Remove whitespace from the key.")

    def save(self, key: str):
        self.check(key)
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
        encoded = nonce + self.cipher(master).encrypt(nonce, key.encode(), self.aad)
        fd, temporary = tempfile.mkstemp(dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(encoded)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.envelope)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def clear(self):
        self.envelope.unlink(missing_ok=True)
