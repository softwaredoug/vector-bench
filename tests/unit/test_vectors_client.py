import asyncio
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from vector_bench.search.vectors_client import (
    VectorsClient,
    _format_update_form_data,
    _post_form,
)
from vector_protocol import decode_updates, encode_updates, encode_update_response


def test_format_update_form_data_round_trips_ids_and_float32_vectors():
    vectors = [
        np.array([1.0, 2.5], dtype=np.float32),
        np.array([-3.0, 4.0], dtype=np.float32),
    ]
    body = _format_update_form_data(
        ["doc one", "doc&two"], vectors
    )

    doc_ids, decoded = decode_updates(body)
    assert doc_ids == ["doc one", "doc&two"]
    np.testing.assert_array_equal(decoded, vectors)


@patch("vector_bench.search.vectors_client._post_form", new_callable=AsyncMock)
def test_update_posts_formatted_batch(mock_post):
    mock_post.return_value = (encode_update_response(7), 0.125)
    client = VectorsClient("127.0.0.1", 8080)

    latency = asyncio.run(
        client.update(["doc one"], [np.array([1, 2], dtype=np.int32)])
    )

    assert latency == (0.125, 7)
    mock_post.assert_awaited_once_with(
        "127.0.0.1",
        8080,
        "/update",
        encode_updates(["doc one"], [np.array([1, 2], dtype=np.int32)]),
        "application/octet-stream",
    )


@patch("vector_bench.search.vectors_client._post_form", new_callable=AsyncMock)
def test_query_posts_form_and_parses_valid_csv_rows(mock_post):
    mock_post.return_value = (b"1,q1,doc-a\nmalformed\n2,q1,doc-b,extra\n", 0.25)
    client = VectorsClient("localhost", 9000)

    result = asyncio.run(client.query("q1", np.array([1.0, 2.0]), top_k=2))

    assert result == (["doc-a", "doc-b"], 0.25)
    mock_post.assert_awaited_once_with(
        "localhost", 9000, "/query", b"query_id=q1&vector=1.0%2C2.0&top_k=2"
    )


@patch("vector_bench.search.vectors_client.perf_counter", side_effect=[1.0, 1.25])
def test_post_form_returns_body_and_latency(mock_counter):
    reader = AsyncMock()
    reader.read.return_value = b"HTTP/1.1 200 OK\r\n\r\nresponse"
    writer = Mock()
    writer.drain = AsyncMock()
    writer.wait_closed = AsyncMock()

    with patch(
        "vector_bench.search.vectors_client.asyncio.open_connection",
        new=AsyncMock(return_value=(reader, writer)),
    ):
        result = asyncio.run(_post_form("127.0.0.1", 80, "/query", b"a=b"))

    assert result == (b"response", 0.25)
    writer.write.assert_called_once()
    writer.drain.assert_awaited_once()
    writer.close.assert_called_once()
    writer.wait_closed.assert_awaited_once()
    mock_counter.assert_any_call()


def test_post_form_raises_for_non_success_response():
    reader = AsyncMock()
    reader.read.return_value = b"HTTP/1.1 400 Bad Request\r\n\r\ninvalid vector"
    writer = Mock()
    writer.drain = AsyncMock()
    writer.wait_closed = AsyncMock()

    with patch(
        "vector_bench.search.vectors_client.asyncio.open_connection",
        new=AsyncMock(return_value=(reader, writer)),
    ):
        with pytest.raises(RuntimeError, match="HTTP/1.1 400 Bad Request: invalid vector"):
            asyncio.run(_post_form("127.0.0.1", 80, "/query", b"a=b"))
