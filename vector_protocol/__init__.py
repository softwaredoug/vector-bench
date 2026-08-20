"""Binary wire format for HTTP vector update requests."""

import struct

import numpy as np


MAGIC = b"VBU1"
_HEADER = struct.Struct("<4sII")
_LENGTH = struct.Struct("<I")
_VERSION = struct.Struct("<Q")


def encode_updates(doc_ids: list[str], vectors: list[np.ndarray]) -> bytes:
    """Encode document IDs and float32 vectors into the update wire format."""
    if len(doc_ids) != len(vectors):
        raise ValueError("doc_ids and vectors must contain the same number of values")

    matrix = np.asarray(vectors, dtype="<f4")
    if matrix.ndim != 2:
        raise ValueError("vectors must be a two-dimensional array")

    body = bytearray(_HEADER.pack(MAGIC, len(doc_ids), matrix.shape[1]))
    for doc_id in doc_ids:
        encoded_id = doc_id.encode("utf-8")
        body.extend(_LENGTH.pack(len(encoded_id)))
        body.extend(encoded_id)
    body.extend(np.ascontiguousarray(matrix, dtype="<f4").tobytes())
    return bytes(body)


def decode_updates(body: bytes) -> tuple[list[str], list[np.ndarray]]:
    """Decode a binary update body into document IDs and float32 vectors."""
    if len(body) < _HEADER.size:
        raise ValueError("update body is shorter than its header")

    magic, count, dimensions = _HEADER.unpack_from(body)
    if magic != MAGIC:
        raise ValueError("invalid update body magic")

    offset = _HEADER.size
    doc_ids = []
    for _ in range(count):
        if offset + _LENGTH.size > len(body):
            raise ValueError("update body is missing a document ID length")
        id_length = _LENGTH.unpack_from(body, offset)[0]
        offset += _LENGTH.size
        if offset + id_length > len(body):
            raise ValueError("update body is missing a document ID")
        try:
            doc_ids.append(body[offset : offset + id_length].decode("utf-8"))
        except UnicodeDecodeError as error:
            raise ValueError("document IDs must be UTF-8") from error
        offset += id_length

    expected_bytes = count * dimensions * np.dtype("<f4").itemsize
    if len(body) - offset != expected_bytes:
        raise ValueError("update body has an invalid vector payload length")

    matrix = np.frombuffer(body, dtype="<f4", count=count * dimensions, offset=offset)
    matrix = matrix.reshape((count, dimensions)).copy()
    return doc_ids, list(matrix)


def encode_update_response(version: int) -> bytes:
    """Encode the index version returned after a successful update."""
    if version < 0:
        raise ValueError("version must be non-negative")
    return _VERSION.pack(version)


def decode_update_response(body: bytes) -> int:
    """Decode the index version returned after a successful update."""
    if len(body) != _VERSION.size:
        raise ValueError("update response must contain one uint64 version")
    return _VERSION.unpack(body)[0]
