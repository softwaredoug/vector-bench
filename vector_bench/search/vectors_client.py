"""Client for interacting with the Vectors API."""
import asyncio
import csv
from time import perf_counter
from urllib.parse import urlencode

import numpy as np

from vector_protocol import encode_updates

_query_parse_seconds = 0.0
_query_parse_count = 0


def query_parse_stats() -> tuple[int, float]:
    """Return the number and total duration of query response parsing."""
    return _query_parse_count, _query_parse_seconds


def _format_update_form_data(
    doc_ids: list[str], vectors: list[np.ndarray]
) -> bytes:
    """Format a vector update batch as the binary update request body."""
    return encode_updates(doc_ids, vectors)


async def _post_form(ip_addr: str,
                     port: int,
                     path: str,
                     body: bytes,
                     content_type: str = "application/x-www-form-urlencoded") -> tuple[bytes, float]:
    """POST a request body and return the successful response body."""
    reader, writer = await asyncio.open_connection(ip_addr, port)
    request = (
        f"POST {path} HTTP/1.1\r\nHost: {ip_addr}:{port}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode() + body
    try:
        started = perf_counter()
        writer.write(request)
        await writer.drain()
        response = await reader.read()
        latency = perf_counter() - started
    finally:
        writer.close()
        await writer.wait_closed()
    headers, _, response_body = response.partition(b"\r\n\r\n")
    if not headers.startswith(b"HTTP/1.1 200") and not headers.startswith(b"HTTP/1.0 200"):
        status = headers.split(b"\r\n", 1)[0].decode()
        detail = response_body.decode(errors="replace").strip()
        raise RuntimeError(f"{status}: {detail}" if detail else status)
    return response_body, latency


class VectorsClient:

    def __init__(self, ip_addr: str, port: int):
        """Initialize the VectorsClient."""
        self.ip_addr = ip_addr
        self.port = port
        pass

    async def update(
        self, doc_ids: list[str], vectors: list[np.ndarray]
    ) -> float:
        """POST one binary vector update batch."""
        body = _format_update_form_data(doc_ids, vectors)
        _, latency = await _post_form(
            self.ip_addr,
            self.port,
            "/update",
            body,
            "application/octet-stream",
        )
        return latency

    async def query(
        self, query_id: str, query_vector: np.ndarray, top_k: int
    ) -> tuple[list[str], float]:
        """POST one form-encoded query and parse returned document IDs."""
        body = urlencode(
            {
                "query_id": query_id,
                "vector": ",".join(str(value) for value in query_vector),
                "top_k": str(top_k),
            }
        ).encode()
        response_body, latency = await _post_form(self.ip_addr, self.port, "/query", body)
        global _query_parse_count, _query_parse_seconds
        parse_started = perf_counter()
        rows = csv.reader(response_body.decode().splitlines())
        result = [row[2] for row in rows if len(row) >= 3]
        _query_parse_count += 1
        _query_parse_seconds += perf_counter() - parse_started

        return result, latency
