"""Bounded gzip proof transport inside JSON submissions."""

import base64
import binascii
import gzip
import io
import zlib

MAX_PROOF_BYTES = 8 * 1024 * 1024
# Gzip may grow an incompressible proof slightly; the decoded limit stays fixed.
MAX_PACKED_PROOF_BYTES = MAX_PROOF_BYTES + 64 * 1024
MAX_PACKED_PROOF_BASE64_CHARS = ((MAX_PACKED_PROOF_BYTES + 2) // 3) * 4


def _decode_base64(encoded: str) -> bytes:
    encoded_limit = MAX_PACKED_PROOF_BASE64_CHARS
    if not isinstance(encoded, str) or not encoded or len(encoded) > encoded_limit:
        raise ValueError("Invalid proof length")
    try:
        packed = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Invalid proof base64") from error
    if not packed or len(packed) > MAX_PACKED_PROOF_BYTES:
        raise ValueError("Invalid proof length")
    if base64.b64encode(packed).decode("ascii") != encoded:
        raise ValueError("Noncanonical proof base64")
    return packed


def decode_proof_base64(encoded: str, proof_raw_bytes: int) -> str:
    """Validate transport bytes and return canonical base64 for the native decoder.

    A bounded read handles the same valid multi-member/padded gzip streams as
    miner submissions, while checking their complete trailers and CRCs.
    """
    packed = _decode_base64(encoded)
    if type(proof_raw_bytes) is not int or not 0 < proof_raw_bytes <= MAX_PROOF_BYTES:
        raise ValueError("Invalid raw proof length")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(packed), mode="rb") as stream:
            proof = stream.read(proof_raw_bytes + 1)
    except (OSError, EOFError, zlib.error) as error:
        raise ValueError("Invalid gzip proof") from error
    if len(proof) != proof_raw_bytes:
        raise ValueError("Gzip proof length mismatch")
    return base64.b64encode(proof).decode("ascii")
