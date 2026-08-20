"""Client for interacting with the Vectors API."""
import asyncio
from time import perf_counter
from urllib.parse import quote_plus, urlencode
import numpy as np
import csv


def _format_update_form_data(
    doc_ids: list[str], vectors: list[np.ndarray]
) -> bytes:
    """Format a vector update batch as application/x-www-form-urlencoded data."""
    fields: list[str] = []
    for doc_id, vector in zip(doc_ids, vectors):
        fields.append(f"doc_id={quote_plus(doc_id, safe='')}")
        # Keep numeric vector delimiters unescaped to reduce request size.
        fields.append(f"vector={','.join(str(value) for value in vector)}")
    return "&".join(fields).encode()


async def _post_form(ip_addr: str,
                     port: int,
                     path: str,
                     body: bytes) -> tuple[bytes, float]:
    """POST a form body and return the successful response body."""
    reader, writer = await asyncio.open_connection(ip_addr, port)
    request = (
        f"POST {path} HTTP/1.1\r\nHost: {ip_addr}:{port}\r\n"
        f"Content-Type: application/x-www-form-urlencoded\r\n"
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
        """POST one form-encoded vector update batch."""
        body = _format_update_form_data(doc_ids, vectors)
        _, latency = await _post_form(self.ip_addr, self.port, "/update", body)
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
        rows = csv.reader(response_body.decode().splitlines())

        return [row[2] for row in rows if len(row) >= 3], latency
