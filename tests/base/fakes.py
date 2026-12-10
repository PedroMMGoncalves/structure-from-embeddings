"""Stand-ins shared by the tests of the accounts."""

from __future__ import annotations


class FakeCipher:
    """A stand-in for Windows DPAPI: reversible, and never the clear text."""

    def protect(self, data: bytes) -> bytes:
        return b"fake:" + bytes(byte ^ 0x5A for byte in data)

    def unprotect(self, data: bytes) -> bytes:
        if not data.startswith(b"fake:"):
            raise ValueError("not ours")
        return bytes(byte ^ 0x5A for byte in data[5:])
