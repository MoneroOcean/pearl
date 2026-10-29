import asyncio
import contextlib
import json
import os
from dataclasses import dataclass
from typing import Any

import fastjsonschema
from miner_utils import get_logger
from pearl_mining import PlainProof

from pearl_gateway.comm.dataclasses import BlockTemplate, MiningJob, MiningPausedError
from pearl_gateway.config import MinerRpcConfig
from pearl_gateway.miner_rpc.proof_transport import decode_proof_base64
from pearl_gateway.miner_rpc.schemas import (
    validate_get_mining_info,
    validate_jsonrpc,
    validate_submit_plain_proof,
)
from pearl_gateway.submission_service import SubmissionService
from pearl_gateway.work_cache import WorkCache

logger = get_logger(__name__)

# Bounded wire allowance for an 8 MiB decoded proof plus base64/JSON overhead.
READER_BUFFER_LIMIT = 12 * 1024 * 1024
CLIENT_READ_TIMEOUT_SECONDS = 65


def _decode_plain_proof(params: dict[str, Any]) -> PlainProof:
    return PlainProof.from_base64(
        decode_proof_base64(
            params["plain_proof"],
            params.get("proof_encoding", "none"),
            params.get("proof_raw_bytes"),
        )
    )


@dataclass
class ClientInfo:
    """Information tracked for each connected miner client."""

    client_id: int
    writer: asyncio.StreamWriter


class MinerRpcServer:
    """
    Raw JSON-RPC server that handles requests from the Miner process over sockets.
    Supports line-delimited JSON-RPC over TCP and Unix Domain Sockets.

    Thread Safety:
        This server uses asyncio and runs entirely in a single thread. Multiple miner
        processes connect via sockets, but each connection is handled by a coroutine
        on the same event loop. All operations on shared state (self.clients, etc.)
        occur between await points and are therefore atomic. No locks are needed.
    """

    def __init__(
        self,
        work_cache: WorkCache,
        submission_service: SubmissionService,
        config: MinerRpcConfig,
    ):
        self.work_cache = work_cache
        self.submission_service = submission_service
        self.config = config
        self.server: asyncio.Server | None = None
        self.clients: dict[int, ClientInfo] = {}
        self._next_client_id = 0
        # Inflate and native parsing are bounded and serialized off the RPC loop.
        self._proof_decode_lock = asyncio.Lock()

    def _allocate_client_id(self) -> int:
        """Allocate a unique client ID."""
        client_id = self._next_client_id
        self._next_client_id += 1
        return client_id

    @staticmethod
    def _jsonrpc_success(result: Any, request_id: int | None) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "result": result, "id": request_id}

    @staticmethod
    def _jsonrpc_error(
        code: int, message: str, request_id: int | None, data: str | None = None
    ) -> dict[str, Any]:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "error": error, "id": request_id}

    async def start(self):
        """Start the RPC server on the configured transport."""
        if self.config.transport == "uds":
            await self._start_uds()
        else:
            await self._start_tcp()

    async def _start_uds(self):
        """Start the server on a Unix Domain Socket."""
        # Ensure the socket file doesn't already exist
        if os.path.exists(self.config.socket_path):
            os.unlink(self.config.socket_path)

        # Start the server
        self.server = await asyncio.start_unix_server(
            self._handle_client, self.config.socket_path, limit=READER_BUFFER_LIMIT
        )

        # Set permissions on the socket file
        os.chmod(self.config.socket_path, 0o600)

        logger.info(f"Miner RPC server listening on Unix socket: {self.config.socket_path}")

    async def _start_tcp(self):
        """Start the server on a TCP port."""
        self.server = await asyncio.start_server(
            self._handle_client, self.config.host, self.config.port, limit=READER_BUFFER_LIMIT
        )

        logger.info(f"Miner RPC server listening on TCP: {self.config.host}:{self.config.port}")

    async def stop(self):
        """Stop the RPC server."""
        if self.server:
            # Close all client connections (use list() to avoid dict mutation during iteration)
            for client_info in list(self.clients.values()):
                if not client_info.writer.is_closing():
                    client_info.writer.close()
                    with contextlib.suppress(asyncio.CancelledError):
                        await client_info.writer.wait_closed()
            self.clients.clear()

            # Close the server
            self.server.close()
            await self.server.wait_closed()
            self.server = None

        # Clean up UDS file if applicable
        if self.config.transport == "uds" and os.path.exists(self.config.socket_path):
            os.unlink(self.config.socket_path)

        logger.info("Miner RPC server stopped")

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Handle a new client connection."""
        client_id = self._allocate_client_id()
        client_info = ClientInfo(client_id=client_id, writer=writer)
        self.clients[client_id] = client_info
        logger.debug(f"New client connected: {client_id}")

        try:
            # Process JSON-RPC requests
            while True:
                try:
                    # Read line-delimited JSON-RPC request
                    line = await asyncio.wait_for(
                        reader.readline(), timeout=CLIENT_READ_TIMEOUT_SECONDS
                    )
                    if not line:
                        break  # Client disconnected

                    # Process the request
                    response = await self._process_request(line.decode().strip(), client_info)

                    # Send response
                    response_line = json.dumps(response) + "\n"
                    writer.write(response_line.encode())
                    await writer.drain()

                except asyncio.CancelledError:
                    break
                except TimeoutError:
                    logger.warning(f"Client read timeout: {client_id}")
                    break
                except ValueError:
                    # StreamReader raises ValueError when a line exceeds its
                    # configured limit. Close instead of retrying the same input.
                    logger.warning(f"Client request exceeds limit: {client_id}")
                    break
                except Exception as e:
                    logger.exception(
                        f"Error processing request from {client_id}: {type(e).__name__}"
                    )
                    response = self._jsonrpc_error(-32000, "Internal error", request_id=None)
                    response_line = json.dumps(response) + "\n"
                    writer.write(response_line.encode())
                    await writer.drain()

        except Exception as e:
            logger.exception(f"Client handler error for {client_id}: {type(e).__name__}")
        finally:
            # Clean up client - single point of removal
            self.clients.pop(client_id, None)

            if not writer.is_closing():
                writer.close()
                with contextlib.suppress(asyncio.CancelledError):
                    await writer.wait_closed()
            logger.debug(f"Client disconnected: {client_id}")

    def _validate_params(
        self, validator, params: Any, request_id: int | None
    ) -> dict[str, Any] | None:
        """Validate JSON-RPC params, returning an error response on failure or None on success."""
        try:
            validator(params)
        except fastjsonschema.exceptions.JsonSchemaException:
            return self._jsonrpc_error(-32602, "Invalid params", request_id)
        return None

    async def _decode_submission_proof(self, params: dict[str, Any]) -> PlainProof:
        await self._proof_decode_lock.acquire()
        decode_task = asyncio.create_task(asyncio.to_thread(_decode_plain_proof, params))

        def release_decode(task: asyncio.Task) -> None:
            self._proof_decode_lock.release()
            # A disconnected caller may no longer await a decoding failure.
            if not task.cancelled():
                task.exception()

        decode_task.add_done_callback(release_decode)
        # Cancellation of the caller must not release capacity while its thread
        # is still inflating or parsing an untrusted proof.
        return await asyncio.shield(decode_task)

    async def _process_request(self, request_line: str, client: ClientInfo) -> dict[str, Any]:
        """Process a single JSON-RPC request with validation."""
        request_id = None

        try:
            body = json.loads(request_line)

            try:
                validate_jsonrpc(body)
            except fastjsonschema.exceptions.JsonSchemaException:
                envelope_id = body.get("id") if isinstance(body, dict) else None
                return self._jsonrpc_error(-32600, "Invalid Request", envelope_id)

            method = body["method"]
            params = body.get("params", {})
            request_id = body["id"]

            logger.debug(f"Processing request: {method}")
            if method == "getMiningInfo":
                if error := self._validate_params(validate_get_mining_info, params, request_id):
                    return error
                # Keep explicit worker_id requests on the legacy variant path.
                # An omitted or empty params object opts into the compact
                # worker-0 recipe response.
                worker_id = params.get("worker_id", 0)
                job = await self.work_cache.get_mining_job(
                    worker_id, include_worker_recipe=not params
                )
                return self._jsonrpc_success(
                    job.to_dict(include_worker_recipe=not params), request_id
                )

            elif method == "submitPlainProof":
                if error := self._validate_params(validate_submit_plain_proof, params, request_id):
                    return error
                try:
                    plain_proof = await self._decode_submission_proof(params)
                except ValueError:
                    return self._jsonrpc_error(-32602, "Invalid proof", request_id)
                mining_job = MiningJob.from_dict(params["mining_job"])
                result = await self.handle_submit_plain_proof(plain_proof, mining_job)
                return self._jsonrpc_success(result, request_id)

            else:
                return self._jsonrpc_error(-32601, f"Method {method} not found", request_id)

        except MiningPausedError as e:
            logger.info(f"Mining paused: {e}")
            return self._jsonrpc_error(e.code, str(e), request_id)

        except json.JSONDecodeError:
            logger.warning("Invalid JSON in request")
            return self._jsonrpc_error(-32700, "Parse error", request_id=None)

        except Exception as e:
            logger.exception(f"Error handling RPC request: {type(e).__name__}")
            return self._jsonrpc_error(-32000, "Internal error", request_id)

    async def handle_submit_plain_proof(
        self, plain_proof: PlainProof, mining_job: MiningJob
    ) -> dict[str, Any]:
        """Handle submitPlainProof requests."""
        logger.trace(f"Submitting plain proof for {mining_job.to_dict()=} and {plain_proof=}")

        if mining_job.worker_id is None:
            template = await self.work_cache.get_template_for_header(
                mining_job.incomplete_header_bytes
            )
        else:
            template = await self.work_cache.get_template_for_header(
                mining_job.incomplete_header_bytes, mining_job.worker_id
            )
        # AsyncMock-based callers from older integrations may not configure the new lookup;
        # retain exact-header behavior without accepting an arbitrary current template.
        if not isinstance(template, BlockTemplate):
            current_template = self.work_cache.current_template
            template = None
            if isinstance(current_template, BlockTemplate):
                if (
                    current_template.header.serialize_without_proof_commitment()
                    == mining_job.incomplete_header_bytes
                ):
                    template = current_template
                elif mining_job.worker_id is not None:
                    try:
                        variant = current_template.for_worker_id(mining_job.worker_id)
                    except ValueError:
                        variant = None
                    if (
                        variant is not None
                        and variant.header.serialize_without_proof_commitment()
                        == mining_job.incomplete_header_bytes
                    ):
                        template = variant

        if template is None:
            logger.warning("Submitted block with unknown or expired header. Skipping submission.")
            return {"status": "rejected: unknown or expired header"}

        # Submit the block via the submission service
        result = await self.submission_service.submit_plain_proof(plain_proof, template)

        logger.info(f"Block submission result: {result}")
        return result
