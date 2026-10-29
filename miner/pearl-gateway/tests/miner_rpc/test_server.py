"""
Unit tests for MinerRpcServer.
"""

import asyncio
import base64
import gzip
import json
import os
import tempfile
import threading
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pearl_gateway.comm.dataclasses import MiningJob, MiningPausedError
from pearl_gateway.config import MinerRpcConfig
from pearl_gateway.miner_rpc.server import ClientInfo, MinerRpcServer
from pearl_gateway.submission_service import SubmissionService
from pearl_gateway.work_cache import WorkCache


@pytest.fixture
def mock_work_cache():
    """Mock WorkCache for testing."""
    cache = AsyncMock(spec=WorkCache)
    return cache


@pytest.fixture
def mock_submission_service():
    """Mock SubmissionService for testing."""
    service = AsyncMock(spec=SubmissionService)
    return service


@pytest.fixture
def tcp_config():
    """TCP transport configuration for testing."""
    return MinerRpcConfig(
        transport="tcp",
        socket_path="",  # Not used for TCP
        port=18443,
    )


@pytest.fixture
def uds_config():
    """UDS transport configuration for testing."""
    return MinerRpcConfig(
        transport="uds",
        socket_path="/tmp/test_miner_rpc.sock",
        port=0,  # Not used for UDS
    )


@pytest.fixture
def no_auth_config():
    """Configuration without authentication."""
    return MinerRpcConfig(
        transport="tcp",
        socket_path="",  # Not used for TCP
        port=18444,
    )


@pytest.fixture
def sample_mining_job(sample_block_template):
    """Create a sample MiningJob for testing."""
    return MiningJob.from_template(sample_block_template)


class TestMinerRpcServerInit:
    """Test MinerRpcServer initialization."""

    def test_init_with_tcp_config(self, mock_work_cache, mock_submission_service, tcp_config):
        """Test server initialization with TCP config."""
        server = MinerRpcServer(mock_work_cache, mock_submission_service, tcp_config)

        assert server.work_cache == mock_work_cache
        assert server.submission_service == mock_submission_service
        assert server.config == tcp_config
        assert server.server is None  # Not started yet
        assert server.clients == {}  # Empty client dict initially

    def test_init_with_uds_config(self, mock_work_cache, mock_submission_service, uds_config):
        """Test server initialization with UDS config."""
        server = MinerRpcServer(mock_work_cache, mock_submission_service, uds_config)

        assert server.work_cache == mock_work_cache
        assert server.submission_service == mock_submission_service
        assert server.config == uds_config
        assert server.server is None  # Not started yet
        assert server.clients == {}  # Empty client dict initially

    def test_init_without_auth(self, mock_work_cache, mock_submission_service, no_auth_config):
        """Test server initialization without authentication."""
        server = MinerRpcServer(mock_work_cache, mock_submission_service, no_auth_config)

        assert server.work_cache == mock_work_cache
        assert server.submission_service == mock_submission_service
        assert server.config == no_auth_config
        assert server.server is None  # Not started yet
        assert server.clients == {}  # Empty client dict initially


class TestMinerRpcServerTransport:
    """Test server transport functionality."""

    @pytest.fixture
    def server(self, mock_work_cache, mock_submission_service, tcp_config):
        return MinerRpcServer(mock_work_cache, mock_submission_service, tcp_config)

    @pytest.fixture
    def uds_server(self, mock_work_cache, mock_submission_service):
        config = MinerRpcConfig(
            transport="uds",
            socket_path=tempfile.mktemp(suffix=".sock"),
        )
        return MinerRpcServer(mock_work_cache, mock_submission_service, config)

    async def test_start_stop_tcp(self, server):
        """Test starting and stopping TCP server."""
        await server.start()
        assert server.server is not None
        assert hasattr(server.server, "close")  # asyncio server has close method

        await server.stop()
        assert server.server is None

    async def test_start_stop_uds(self, uds_server):
        """Test starting and stopping UDS server."""
        socket_path = uds_server.config.socket_path

        await uds_server.start()
        assert os.path.exists(socket_path)
        assert uds_server.server is not None
        assert hasattr(uds_server.server, "close")  # asyncio server has close method

        await uds_server.stop()
        assert not os.path.exists(socket_path)
        assert uds_server.server is None

    async def test_uds_socket_permissions(self, uds_server):
        """Test UDS socket file permissions."""
        socket_path = uds_server.config.socket_path

        await uds_server.start()

        # Check that socket file has correct permissions (0o600)
        stat_info = os.stat(socket_path)
        permissions = stat_info.st_mode & 0o777
        assert permissions == 0o600

        await uds_server.stop()


class TestMinerRpcServerHandlers:
    """Test individual handler methods."""

    @pytest.fixture
    def server(self, mock_work_cache, mock_submission_service, no_auth_config):
        return MinerRpcServer(mock_work_cache, mock_submission_service, no_auth_config)

    async def test_handle_submit_plain_proof(
        self, server, sample_plain_proof, sample_mining_job, sample_block_template
    ):
        """Test submitPlainProof handler."""
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        result = await server.handle_submit_plain_proof(sample_plain_proof, sample_mining_job)

        # Verify the submission service was called with correct arguments
        server.submission_service.submit_plain_proof.assert_called_once_with(
            sample_plain_proof, sample_block_template
        )
        assert result == {"status": "accepted"}

    async def test_handle_submit_plain_proof_selects_exact_worker_template(
        self, server, sample_plain_proof, sample_block_template
    ):
        work_cache = WorkCache()
        await work_cache.update_template(sample_block_template)
        worker_job = await work_cache.get_mining_job(9)
        server.work_cache = work_cache

        await server.handle_submit_plain_proof(sample_plain_proof, worker_job)

        submitted_template = server.submission_service.submit_plain_proof.await_args.args[1]
        assert submitted_template.worker_id == 9
        assert (
            submitted_template.header.serialize_without_proof_commitment()
            == worker_job.incomplete_header_bytes
        )

    async def test_handle_submit_plain_proof_regenerates_worker_on_cache_miss(
        self, server, sample_plain_proof, sample_block_template
    ):
        work_cache = WorkCache()
        await work_cache.update_template(sample_block_template)
        worker_job = await work_cache.get_mining_job(9)

        # A gateway restart retains the current base template but loses variant indexes.
        work_cache._variants_by_worker_id.clear()
        work_cache._templates_by_header.clear()
        server.work_cache = work_cache

        await server.handle_submit_plain_proof(sample_plain_proof, worker_job)

        submitted_template = server.submission_service.submit_plain_proof.await_args.args[1]
        assert submitted_template.worker_id == worker_job.worker_id == 9
        assert (
            submitted_template.header.serialize_without_proof_commitment()
            == worker_job.incomplete_header_bytes
        )

    async def test_handle_submit_plain_proof_rejects_expired_header(
        self, server, sample_plain_proof, sample_block_template
    ):
        work_cache = WorkCache()
        await work_cache.update_template(sample_block_template)
        old_job = await work_cache.get_mining_job(9)
        await work_cache.invalidate()
        server.work_cache = work_cache

        result = await server.handle_submit_plain_proof(sample_plain_proof, old_job)

        server.submission_service.submit_plain_proof.assert_not_awaited()
        assert result == {"status": "rejected: unknown or expired header"}

    async def test_handle_submit_plain_proof_rejects_regenerated_header_mismatch(
        self, server, sample_plain_proof, sample_block_template
    ):
        work_cache = WorkCache()
        await work_cache.update_template(sample_block_template)
        worker_job = await work_cache.get_mining_job(9)
        mismatched_header = (
            bytes([worker_job.incomplete_header_bytes[0] ^ 1])
            + worker_job.incomplete_header_bytes[1:]
        )
        mismatched_job = replace(worker_job, incomplete_header_bytes=mismatched_header)

        work_cache._variants_by_worker_id.clear()
        work_cache._templates_by_header.clear()
        server.work_cache = work_cache

        result = await server.handle_submit_plain_proof(sample_plain_proof, mismatched_job)

        server.submission_service.submit_plain_proof.assert_not_awaited()
        assert result == {"status": "rejected: unknown or expired header"}

    async def test_handle_submit_plain_proof_rejects_mock_lookup_mismatch(
        self, server, sample_plain_proof, sample_block_template
    ):
        server.work_cache.current_template = sample_block_template
        worker_job = MiningJob.from_template(sample_block_template.for_worker_id(9))
        mismatched_header = (
            bytes([worker_job.incomplete_header_bytes[0] ^ 1])
            + worker_job.incomplete_header_bytes[1:]
        )
        mismatched_job = replace(worker_job, incomplete_header_bytes=mismatched_header)

        result = await server.handle_submit_plain_proof(sample_plain_proof, mismatched_job)

        server.submission_service.submit_plain_proof.assert_not_awaited()
        assert result == {"status": "rejected: unknown or expired header"}


class TestMinerRpcServerJsonRpc:
    """Test JSON-RPC request handling."""

    @pytest.fixture
    def server(self, mock_work_cache, mock_submission_service, no_auth_config):
        return MinerRpcServer(mock_work_cache, mock_submission_service, no_auth_config)

    @pytest.fixture
    def mock_client(self):
        """Create a mock ClientInfo for testing."""
        return ClientInfo(client_id=0, writer=MagicMock())

    async def test_valid_get_mining_info_request(self, server, sample_mining_job, mock_client):
        """Test valid getMiningInfo JSON-RPC request."""
        server.work_cache.get_mining_job.return_value = sample_mining_job

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 1
        assert response.get("error") is None
        assert "result" in response

    async def test_get_mining_info_returns_base_recipe(
        self, server, sample_block_template, mock_client
    ):
        """Empty params return worker 0 plus the compact derivation recipe."""
        server.work_cache.get_mining_job.return_value = MiningJob.from_template(
            sample_block_template, include_worker_recipe=True
        )

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        result = response["result"]
        assert result["worker_id"] == 0
        assert {
            "worker_coinbase_bytes",
            "worker_coinbase_offset",
            "worker_merkle_branch",
        }.issubset(result)
        server.work_cache.get_mining_job.assert_awaited_once_with(0, include_worker_recipe=True)

    async def test_get_mining_info_preserves_explicit_worker_variant(
        self, server, sample_block_template, mock_client
    ):
        worker_job = MiningJob.from_template(sample_block_template.for_worker_id(255))
        server.work_cache.get_mining_job.return_value = worker_job

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {"worker_id": 255},
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        result = response["result"]
        assert result["worker_id"] == 255
        assert "worker_coinbase_bytes" not in result
        assert "worker_coinbase_offset" not in result
        assert "worker_merkle_branch" not in result
        server.work_cache.get_mining_job.assert_awaited_once_with(255, include_worker_recipe=False)

    async def test_valid_submit_block_request(
        self,
        server,
        sample_mining_job,
        sample_block_template,
        submit_plain_proof_params,
        mock_client,
    ):
        """Test valid submitPlainProof JSON-RPC request."""
        server.work_cache.get_mining_job.return_value = sample_mining_job
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "submitPlainProof",
                "params": submit_plain_proof_params,
                "id": 2,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["jsonrpc"] == "2.0"
        assert response["id"] == 2
        assert response.get("error") is None
        assert response["result"] == {"status": "accepted"}
        server.submission_service.submit_plain_proof.assert_awaited_once()

    async def test_submit_gzip_preserves_native_proof(
        self, server, sample_block_template, submit_plain_proof_params, mock_client
    ):
        params = submit_plain_proof_params.copy()
        raw = gzip.decompress(base64.b64decode(params["plain_proof"]))
        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.return_value = {"status": "accepted"}

        response = await server._process_request(
            json.dumps({"jsonrpc": "2.0", "method": "submitPlainProof", "params": params, "id": 2}),
            mock_client,
        )

        assert response["result"] == {"status": "accepted"}
        submitted = server.submission_service.submit_plain_proof.await_args.args[0]
        assert base64.b64decode(submitted.to_base64()) == raw

    @pytest.mark.parametrize("moe", [False, True])
    async def test_native_decoder_preserves_dense_and_moe_transport(
        self, server, make_dummy_plain_proof, moe
    ):
        # These are serialization fixtures, not claims of consensus validity.
        proof = make_dummy_plain_proof(moe=moe)
        encoded = proof.to_base64()
        raw = base64.b64decode(encoded)
        params = {
            "plain_proof": base64.b64encode(gzip.compress(raw)).decode(),
            "proof_encoding": "gzip",
            "proof_raw_bytes": len(raw),
        }

        decoded = await server._decode_submission_proof(params)

        assert decoded.to_base64() == encoded
        assert decoded.min_cert_version == proof.min_cert_version

    @pytest.mark.parametrize("encoding", [None, "none"])
    async def test_legacy_raw_rejected_before_native_decode(
        self, server, sample_plain_proof, submit_plain_proof_params, mock_client, monkeypatch, encoding
    ):
        params = {
            "plain_proof": sample_plain_proof.to_base64(),
            "mining_job": submit_plain_proof_params["mining_job"],
        }
        if encoding is not None:
            params["proof_encoding"] = encoding
            params["proof_raw_bytes"] = len(base64.b64decode(params["plain_proof"]))
        decode = AsyncMock()
        monkeypatch.setattr(server, "_decode_submission_proof", decode)
        response = await server._process_request(
            json.dumps({"jsonrpc": "2.0", "method": "submitPlainProof", "params": params, "id": 2}),
            mock_client,
        )
        assert response["error"]["code"] == -32602
        decode.assert_not_awaited()
        server.submission_service.submit_plain_proof.assert_not_awaited()

    async def test_invalid_gzip_does_not_reach_submission(
        self, server, submit_plain_proof_params, mock_client
    ):
        params = {
            **submit_plain_proof_params,
            "plain_proof": "AAAA",
            "proof_encoding": "gzip",
            "proof_raw_bytes": 1,
        }
        response = await server._process_request(
            json.dumps({"jsonrpc": "2.0", "method": "submitPlainProof", "params": params, "id": 2}),
            mock_client,
        )
        assert response["error"]["code"] == -32602
        server.submission_service.submit_plain_proof.assert_not_awaited()

    async def test_decode_capacity_survives_caller_cancellation(self, server, monkeypatch):
        started = threading.Event()
        release = threading.Event()
        calls = []

        def decode(params):
            calls.append(params)
            started.set()
            assert release.wait(5)
            return params

        monkeypatch.setattr("pearl_gateway.miner_rpc.server._decode_plain_proof", decode)
        first = asyncio.create_task(server._decode_submission_proof({"id": 1}))
        await asyncio.to_thread(started.wait, 5)
        assert started.is_set()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert server._proof_decode_lock.locked()
        second = asyncio.create_task(server._decode_submission_proof({"id": 2}))
        await asyncio.sleep(0)
        assert len(calls) == 1
        assert not second.done()
        release.set()
        assert await second == {"id": 2}
        assert not server._proof_decode_lock.locked()

    async def test_submit_request_waits_for_submission_service(
        self,
        server,
        sample_block_template,
        submit_plain_proof_params,
        mock_client,
    ):
        started = asyncio.Event()
        release = asyncio.Event()

        async def delayed_submission(*args):
            started.set()
            await release.wait()
            return {"status": "accepted"}

        server.work_cache.current_template = sample_block_template
        server.submission_service.submit_plain_proof.side_effect = delayed_submission

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "submitPlainProof",
                "params": submit_plain_proof_params,
                "id": 3,
            }
        )

        task = asyncio.create_task(server._process_request(request_line, mock_client))
        await started.wait()
        assert not task.done()
        release.set()
        response = await task

        assert response["result"] == {"status": "accepted"}

    async def test_invalid_json_request(self, server, mock_client):
        """Test handling of invalid JSON."""
        request_line = "{ invalid json"

        response = await server._process_request(request_line, mock_client)

        assert response["error"]["code"] == -32700
        assert response["error"]["message"] == "Parse error"

    async def test_invalid_jsonrpc_envelope(self, server, mock_client):
        """Test handling of invalid JSON-RPC envelope."""
        request_line = json.dumps(
            {
                "jsonrpc": "1.0",  # Invalid version
                "method": "getMiningInfo",
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["error"]["code"] == -32600
        assert response["error"]["message"] == "Invalid Request"

    async def test_unknown_method(self, server, mock_client):
        """Test handling of unknown method."""
        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "unknownMethod",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["error"]["code"] == -32601
        assert "Method unknownMethod not found" in response["error"]["message"]

    async def test_invalid_method_params(self, server, mock_client):
        """Test handling of invalid method parameters."""
        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {
                    "invalid_param": "should_not_be_here"
                },  # getMiningInfo should be empty object
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["error"]["code"] == -32602
        assert response["error"]["message"] == "Invalid params"

    async def test_mining_paused_error(self, server, mock_client):
        """Test handling of MiningPausedError."""
        server.work_cache.get_mining_job.side_effect = MiningPausedError("Node not ready")

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["error"]["code"] == -32001
        assert "mining_paused" in response["error"]["message"]

    async def test_general_exception_handling(self, server, mock_client):
        """Test handling of general exceptions."""
        server.work_cache.get_mining_job.side_effect = Exception("Unexpected error")

        request_line = json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
        )

        response = await server._process_request(request_line, mock_client)

        assert response["error"]["code"] == -32000
        assert "Internal error" in response["error"]["message"]


@pytest.mark.integration
class TestMinerRpcServerIntegration:
    """Integration tests requiring actual server startup."""

    @pytest.fixture
    async def running_server(self, mock_work_cache, mock_submission_service):
        """Start a test server and clean up after test."""
        config = MinerRpcConfig(
            transport="tcp",
            socket_path="",  # Required field
            port=18445,  # Use different port to avoid conflicts
        )
        server = MinerRpcServer(mock_work_cache, mock_submission_service, config)
        await server.start()
        yield server
        await server.stop()

    async def test_real_socket_request(self, running_server, sample_mining_job):
        """Test actual raw JSON-RPC request to running server."""
        running_server.work_cache.get_mining_job.return_value = sample_mining_job

        # Connect to the server using raw socket
        reader, writer = await asyncio.open_connection("127.0.0.1", 18445)

        try:
            # Send JSON-RPC request
            request = {
                "jsonrpc": "2.0",
                "method": "getMiningInfo",
                "params": {},
                "id": 1,
            }
            request_line = json.dumps(request) + "\n"
            writer.write(request_line.encode())
            await writer.drain()

            # Read response
            response_line = await reader.readline()
            data = json.loads(response_line.decode().strip())

            assert data["jsonrpc"] == "2.0"
            assert data["id"] == 1
            assert data.get("error") is None
            assert "result" in data

        finally:
            writer.close()
            await writer.wait_closed()
