import base64
import gzip
import os
import unittest

from pearl_gateway.miner_rpc.proof_transport import (
    MAX_PACKED_PROOF_BYTES,
    MAX_PROOF_BYTES,
    decode_proof_base64,
)


class TestProofTransport(unittest.TestCase):
    def test_raw_and_gzip_decode_identically(self):
        raw = b"proof" * 1000
        encoded = base64.b64encode(raw).decode()
        self.assertEqual(decode_proof_base64(encoded), encoded)
        self.assertEqual(decode_proof_base64(encoded, "none"), encoded)
        packed = base64.b64encode(gzip.compress(raw)).decode()
        self.assertEqual(decode_proof_base64(packed, "gzip", len(raw)), encoded)

    def test_accepts_valid_concatenated_members_and_zero_padding(self):
        packed = gzip.compress(b"first") + gzip.compress(b"second") + b"\0" * 8
        decoded = decode_proof_base64(base64.b64encode(packed).decode(), "gzip", 11)
        self.assertEqual(base64.b64decode(decoded), b"firstsecond")

    def test_rejects_invalid_gzip_and_inexact_expansion(self):
        raw = b"proof" * 1000
        packed = gzip.compress(raw)
        for value, size in [
            (b"not-gzip", len(raw)),
            (packed[:-4], len(raw)),
            (packed + b"junk", len(raw)),
            (packed, len(raw) - 1),
            (packed, len(raw) + 1),
            (packed[:-5] + bytes([packed[-5] ^ 1]) + packed[-4:], len(raw)),
        ]:
            with self.subTest(size=size, length=len(value)), self.assertRaises(ValueError):
                decode_proof_base64(base64.b64encode(value).decode(), "gzip", size)

    def test_requires_canonical_base64_and_gzip_length(self):
        for value in ["", "Zg=", "Zh==", "Zm9=", "Zg==\n", "!!!!", "éééé"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                decode_proof_base64(value)
        packed = base64.b64encode(gzip.compress(b"proof")).decode()
        for size in [None, 0, -1, 1.5, True, MAX_PROOF_BYTES + 1]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                decode_proof_base64(packed, "gzip", size)
        with self.assertRaises(ValueError):
            decode_proof_base64("Zg==", "none", 1)
        with self.assertRaises(ValueError):
            decode_proof_base64("Zg==", "zlib", 1)

    def test_maximum_raw_proof_and_expansion_limit(self):
        raw = b"\0" * MAX_PROOF_BYTES
        packed = base64.b64encode(gzip.compress(raw)).decode()
        self.assertEqual(
            len(base64.b64decode(decode_proof_base64(packed, "gzip", len(raw)))), len(raw)
        )
        oversized = base64.b64encode(gzip.compress(raw + b"\0")).decode()
        with self.assertRaises(ValueError):
            decode_proof_base64(oversized, "gzip", MAX_PROOF_BYTES)
        with self.assertRaises(ValueError):
            decode_proof_base64(base64.b64encode(raw + b"\0").decode())

    def test_gzip_overhead_does_not_exclude_maximum_incompressible_proof(self):
        raw = os.urandom(MAX_PROOF_BYTES)
        packed = gzip.compress(raw, compresslevel=1)
        self.assertGreater(len(packed), MAX_PROOF_BYTES)
        self.assertLessEqual(len(packed), MAX_PACKED_PROOF_BYTES)
        decoded = decode_proof_base64(base64.b64encode(packed).decode(), "gzip", len(raw))
        self.assertEqual(base64.b64decode(decoded), raw)


if __name__ == "__main__":
    unittest.main()
