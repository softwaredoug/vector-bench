"""A PyLucene KNN vector search experiment."""
# pyright: reportMissingImports=false

from dataclasses import dataclass
import sys
import tempfile
import threading
import time
from typing import Any

import h5py
import lucene
import numpy as np
from tqdm import tqdm

lucene.initVM()

from org.apache.lucene.analysis.core import WhitespaceAnalyzer  # noqa: E402
from org.apache.lucene.document import (  # noqa: E402
    Document,
    Field,
    KnnFloatVectorField,
    StringField,
)
from org.apache.lucene.index import (  # noqa: E402
    DirectoryReader,
    IndexWriter,
    IndexWriterConfig,
    Term,
    VectorSimilarityFunction,
)
from org.apache.lucene.search import IndexSearcher, KnnFloatVectorQuery  # noqa: E402
from org.apache.lucene.store import MMapDirectory  # noqa: E402
from java.nio.file import Paths  # noqa: E402

from .serve import MAX_TOP_K, serve  # noqa: E402

# COMMIT_DOCUMENT_THRESHOLD = 50_000
# COMMIT_TIME_SECONDS = 5 * 60

COMMIT_DOCUMENT_THRESHOLD = 1_000
COMMIT_TIME_SECONDS = 30


@dataclass
class VectorIndex:
    """A static Lucene in-memory vector index."""

    directory: Any
    reader: Any
    writer: Any
    searcher: IndexSearcher
    stored_fields: Any
    temporary_directory: Any
    lock: Any
    docs_since_commit: int
    last_commit_time: float

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "VectorIndex":
        """Build a Lucene KNN vector index from the HDF5 corpus."""
        temporary_directory = tempfile.TemporaryDirectory(prefix="pylucene-")
        directory = MMapDirectory(Paths.get(temporary_directory.name))
        writer = IndexWriter(directory, IndexWriterConfig(WhitespaceAnalyzer()))
        try:
            total = len(doc_ids)
            num_docs = 0
            for doc_id, vector in tqdm(zip(doc_ids, vectors), total=total, file=sys.stdout, desc="Indexing", unit="doc"):
                if isinstance(doc_id, bytes):
                    doc_id = doc_id.decode()
                document = Document()
                document.add(StringField("doc_id", str(doc_id), Field.Store.YES))
                document.add(
                    KnnFloatVectorField(
                        "vector",
                        np.asarray(vector, dtype=np.float32).tolist(),
                        VectorSimilarityFunction.DOT_PRODUCT,
                    )
                )
                writer.addDocument(document)
                num_docs += 1
                if num_docs % 100000 == 0:
                    writer.commit()
            writer.commit()
            reader = DirectoryReader.open(writer)
        except Exception:
            writer.close()
            temporary_directory.cleanup()
            raise

        searcher = IndexSearcher(reader)
        return VectorIndex(
            directory=directory,
            reader=reader,
            writer=writer,
            searcher=searcher,
            stored_fields=searcher.storedFields(),
            temporary_directory=temporary_directory,
            lock=threading.RLock(),
            docs_since_commit=0,
            last_commit_time=time.monotonic(),
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and Lucene scores."""
        getattr(lucene, "getVMEnv")().attachCurrentThread()
        if top_k is None:
            top_k = MAX_TOP_K
        with self.lock:
            query = KnnFloatVectorQuery(
                "vector",
                np.asarray(query_vector, dtype=np.float32).tolist(),
                top_k,
            )
            top_docs = self.searcher.search(query, top_k)
            return [
                (
                    rank,
                    self.stored_fields.document(score_doc.doc).get("doc_id"),
                    float(score_doc.score),
                )
                for rank, score_doc in enumerate(top_docs.scoreDocs, start=1)
            ]

    def update(self, doc_ids: list[str], vectors: list[np.ndarray]) -> None:
        """Replace vectors and refresh the searcher for new queries."""
        if len(doc_ids) != len(vectors):
            raise ValueError("Document IDs and vectors must have the same length")
        getattr(lucene, "getVMEnv")().attachCurrentThread()
        for doc_id, vector in zip(doc_ids, vectors):
            self.writer.updateDocument(
                Term("doc_id", doc_id), self._document(doc_id, vector)
            )
        now = time.monotonic()
        with self.lock:
            self.docs_since_commit += len(doc_ids)
            if (
                self.docs_since_commit >= COMMIT_DOCUMENT_THRESHOLD
                or now - self.last_commit_time >= COMMIT_TIME_SECONDS
            ):
                self.writer.commit()
                self.docs_since_commit = 0
                self.last_commit_time = now
            new_reader = DirectoryReader.openIfChanged(self.reader, self.writer)
            if new_reader is not None:
                old_reader = self.reader
                self.reader = new_reader
                self.searcher = IndexSearcher(new_reader)
                self.stored_fields = self.searcher.storedFields()
                old_reader.close()

    def close(self) -> None:
        """Release Lucene resources."""
        if self.docs_since_commit:
            self.writer.commit()
            self.docs_since_commit = 0
            self.last_commit_time = time.monotonic()
        self.reader.close()
        self.writer.close()
        self.directory.close()
        self.temporary_directory.cleanup()

    @staticmethod
    def _document(doc_id: str, vector: np.ndarray) -> Document:
        document = Document()
        document.add(StringField("doc_id", doc_id, Field.Store.YES))
        document.add(
            KnnFloatVectorField(
                "vector",
                np.asarray(vector, dtype=np.float32).tolist(),
                VectorSimilarityFunction.DOT_PRODUCT,
            )
        )
        return document


def main(argv=None) -> None:
    """Run the PyLucene index with the shared standalone server."""
    serve(VectorIndex, argv)


if __name__ == "__main__":
    main(sys.argv[1:])
