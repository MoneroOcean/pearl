import fastjsonschema

from pearl_gateway.comm.dataclasses import (
    MAX_WORKER_COINBASE_BYTES,
    MAX_WORKER_MERKLE_BRANCH_BYTES,
)
from pearl_gateway.miner_rpc.proof_transport import (
    MAX_PACKED_PROOF_BASE64_CHARS,
    MAX_PROOF_BASE64_CHARS,
    MAX_PROOF_BYTES,
)

"""
JSON Schema definitions for validating JSON-RPC requests in PearlGateway.
"""

# Schema for the JSON-RPC request envelope
JSON_RPC_SCHEMA = {
    "type": "object",
    "required": ["jsonrpc", "method", "id"],
    "properties": {
        "jsonrpc": {"type": "string", "enum": ["2.0"]},
        "method": {"type": "string"},
        "params": {"type": "object"},
        "id": {"type": ["string", "number", "null"]},
    },
    "additionalProperties": False,
}

# Schema for getMiningInfo request.  Empty params keep the worker-0 behavior.
GET_MINING_INFO_SCHEMA = {
    "type": "object",
    "properties": {
        "worker_id": {"type": "integer", "minimum": 0, "maximum": 255},
    },
    "additionalProperties": False,
}

# Base64 pattern for encoding
BASE64_PATTERN = "^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$"
MAX_WORKER_COINBASE_BASE64_CHARS = ((MAX_WORKER_COINBASE_BYTES + 2) // 3) * 4
MAX_WORKER_MERKLE_BRANCH_BASE64_CHARS = ((MAX_WORKER_MERKLE_BRANCH_BYTES + 2) // 3) * 4

# Schema for submitPlainProof request - simplified to just base64 string + mining_job
SUBMIT_PLAIN_PROOF_SCHEMA = {
    "type": "object",
    "required": [
        "plain_proof",
        "mining_job",
    ],
    "properties": {
        "plain_proof": {
            "type": "string",
            "pattern": BASE64_PATTERN,
            "minLength": 4,
            "maxLength": MAX_PACKED_PROOF_BASE64_CHARS,
        },
        "proof_encoding": {"type": "string", "enum": ["none", "gzip"]},
        "proof_raw_bytes": {"type": "integer", "minimum": 1, "maximum": MAX_PROOF_BYTES},
        "mining_job": {
            "type": "object",
            "required": ["incomplete_header_bytes", "target", "cert_version"],
            "properties": {
                "incomplete_header_bytes": {
                    "type": "string",
                    "pattern": BASE64_PATTERN,
                    "minLength": 104,
                    "maxLength": 104,
                },
                "target": {"type": "integer", "minimum": 1},
                "target_decimal": {
                    "type": "string",
                    "pattern": "^[1-9][0-9]{0,77}$",
                },
                "cert_version": {"type": "integer", "minimum": 1},
                "expected_reward": {"type": "integer", "minimum": 0},
                "worker_id": {"type": "integer", "minimum": 0, "maximum": 255},
                "worker_coinbase_bytes": {
                    "type": "string",
                    "pattern": BASE64_PATTERN,
                    "minLength": 4,
                    "maxLength": MAX_WORKER_COINBASE_BASE64_CHARS,
                },
                "worker_coinbase_offset": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_WORKER_COINBASE_BYTES - 1,
                },
                "worker_merkle_branch": {
                    "type": "string",
                    "pattern": BASE64_PATTERN,
                    "maxLength": MAX_WORKER_MERKLE_BRANCH_BASE64_CHARS,
                },
            },
            "additionalProperties": False,
        },
    },
    "allOf": [
        {
            "if": {
                "properties": {"proof_encoding": {"const": "gzip"}},
                "required": ["proof_encoding"],
            },
            "then": {"required": ["proof_raw_bytes"]},
            "else": {
                "not": {"required": ["proof_raw_bytes"]},
                "properties": {"plain_proof": {"maxLength": MAX_PROOF_BASE64_CHARS}},
            },
        }
    ],
    "additionalProperties": False,
}

# Pre-compile validators for better performance
validate_jsonrpc = fastjsonschema.compile(JSON_RPC_SCHEMA)
validate_get_mining_info = fastjsonschema.compile(GET_MINING_INFO_SCHEMA)
validate_submit_plain_proof = fastjsonschema.compile(SUBMIT_PLAIN_PROOF_SCHEMA)
