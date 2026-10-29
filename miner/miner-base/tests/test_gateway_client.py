import base64
import gzip
from unittest.mock import Mock, patch

from miner_base.gateway_client import MiningClient


def test_submit_proof_packs_only_proof_and_preserves_job(sample_plain_proof, sample_mining_job):
    config = Mock()
    with patch("miner_base.gateway_client.JSONRPCClient") as rpc:
        client = MiningClient(config)
        client.submit_plain_proof(sample_plain_proof, sample_mining_job)

    method, params = rpc.return_value.call.call_args.args
    assert method == "submitPlainProof"
    assert params["proof_encoding"] == "gzip"
    raw = base64.b64decode(sample_plain_proof.to_base64())
    assert gzip.decompress(base64.b64decode(params["plain_proof"])) == raw
    assert params["proof_raw_bytes"] == len(raw)
    assert params["mining_job"] == sample_mining_job.to_dict()
