from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests
from fastapi import UploadFile

from app.config import ROOT_DIR, get_settings
from app.llm.client import LLMClient

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = {
    '.txt', '.md', '.markdown',
    '.py', '.js', '.jsx', '.ts', '.tsx',
    '.java', '.cpp', '.c', '.h', '.hpp',
    '.cs', '.go', '.rs', '.rb', '.php',
    '.swift', '.kt', '.sql',
    '.html', '.css', '.scss',
    '.json', '.yaml', '.yml', '.xml',
    '.csv', '.log',
}
BINARY_UNSUPPORTED_EXTENSIONS = {
    '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.ico', '.tif', '.tiff',
    '.svgz', '.zip', '.tar', '.gz', '.7z', '.rar',
    '.exe', '.dll', '.so', '.dylib', '.bin',
    '.mp3', '.mp4', '.wav', '.mov', '.avi',
    '.woff', '.woff2', '.ttf', '.otf', '.pyc',
}

HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/{model}"
    "/pipeline/feature-extraction"
)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per file guard for low-RAM hosts
LEXICAL_MODEL_LABEL = "lexical-hash-384 (local fallback)"
LOCAL_MINILM_LABEL = "all-MiniLM-L6-v2 (local ONNX)"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "tell", "that", "the", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "would", "can", "could",
    "please", "give", "show", "about", "there", "was", "were",
})


def _tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) > 1 and tok not in _STOPWORDS:
            if len(tok) > 4 and tok.endswith("ing"):
                stem = tok[:-3]
            elif len(tok) > 3 and tok.endswith("es"):
                stem = tok[:-2]
            elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
                stem = tok[:-1]
            else:
                stem = tok
            tokens.append(stem)
        elif tok.isdigit():
            tokens.append(tok)
    return tokens


def _hash_feature(vec: list[float], feature: str, weight: float) -> None:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "big")
    bucket = raw % EMBEDDING_DIM
    sign = 1.0 if ((raw >> 16) & 1) == 0 else -1.0
    vec[bucket] += sign * weight


def _lexical_hash_embedding(text: str) -> list[float]:
    """Deterministic 384-dim zero-dependency fallback embedding."""
    vec = [0.0] * EMBEDDING_DIM
    tokens = _tokenize(text)
    for tok in tokens:
        _hash_feature(vec, f"w:{tok}", 3.0)
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                _hash_feature(vec, f"c3:{tok[i:i+3]}", 0.3)
    for i in range(len(tokens) - 1):
        _hash_feature(vec, f"bi:{tokens[i]}_{tokens[i+1]}", 0.8)
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        inv = 1.0 / norm
        return [v * inv for v in vec]
    # Keep a non-zero unit vector so cosine distance stays well-defined.
    vec[0] = 1.0
    return vec


class RAGService:
    def __init__(self, min_score_threshold: float | None = None) -> None:
        self._collection_name = 'algolens_knowledge'
        self._storage_path = ROOT_DIR / 'storage' / 'chroma'
        self._embedding_model_name = DEFAULT_EMBEDDING_MODEL
        self._chunk_size = 900
        self._chunk_overlap = 160
        self._splitter = self._build_splitter()
        self._llm = LLMClient()
        self._collection = None
        self._hf_token = get_settings().hf_token
        self._graph = None
        self._local_embedder = None
        self._embed_mode: str | None = None
        if min_score_threshold is not None:
            from app.services.graph_workflow import _validate_threshold
            self._min_score_override: float | None = _validate_threshold(min_score_threshold)
        else:
            self._min_score_override = None

    @property
    def min_score_threshold(self) -> float:
        """Active cosine short-circuit threshold for the current embedding backend."""
        if self._min_score_override is not None:
            return self._min_score_override
        from app.services.graph_workflow import resolve_min_score_threshold
        return resolve_min_score_threshold(self._embed_mode)

    @property
    def embedding_model_name(self) -> str:
        if self._embed_mode == "lexical-hash":
            return LEXICAL_MODEL_LABEL
        if self._embed_mode == "local-minilm":
            return LOCAL_MINILM_LABEL
        return self._embedding_model_name

    def _build_splitter(self):
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            logger.warning(
                'LangChain text splitters are not installed; using fallback chunking.'
            )
            return None
        return RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            separators=['\n\n', '\n', '. ', ' ', ''],
        )

    def _split_text(self, text: str) -> list[str]:
        if self._splitter is not None:
            return self._splitter.split_text(text)
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self._chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += self._chunk_size - self._chunk_overlap
            if start <= (end - self._chunk_size):
                break
        return chunks

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                'ChromaDB is not installed. Run pip install -r backend/requirements.txt.'
            ) from exc

        use_persistent = os.getenv('CHROMA_PERSISTENT', 'false').lower() == 'true'
        if use_persistent:
            self._storage_path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self._storage_path))
        else:
            client = chromadb.Client()

        self._collection = client.get_or_create_collection(
            name=self._collection_name,
            metadata={'hnsw:space': 'cosine'},
        )
        return self._collection

    def _embed_lexical(self, texts: list[str]) -> list[list[float]]:
        """Zero-dependency fallback so ingestion/search never 500 on low-RAM hosts."""
        return [_lexical_hash_embedding(text) for text in texts]

    def _ensure_embed_mode(self, mode: str) -> None:
        """Re-index stored documents if fallback changes the active vector space."""
        if self._embed_mode is None or self._embed_mode == mode:
            self._embed_mode = mode
            return
        old_mode = self._embed_mode
        self._embed_mode = mode
        if self._collection is None or self._collection.count() == 0:
            return
        logger.warning(
            "Embedding backend switched (%s -> %s); re-indexing stored chunks.",
            old_mode,
            mode,
        )
        snapshot = self._collection.get(include=["documents", "metadatas"])
        ids = snapshot.get("ids") or []
        docs = snapshot.get("documents") or []
        metas = snapshot.get("metadatas") or []
        if not ids:
            return
        if mode == "lexical-hash":
            vectors = self._embed_lexical(docs)
        elif mode == "local-minilm":
            vectors = self._embed_local(docs)
        else:
            return
        self._collection.update(
            ids=ids,
            documents=docs,
            metadatas=metas,
            embeddings=vectors,
        )

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Fallback to ChromaDB's built-in MiniLM-L6-v2 ONNX embedder."""
        if not texts:
            return []
        try:
            if self._local_embedder is None:
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                self._local_embedder = DefaultEmbeddingFunction()
            vectors = self._local_embedder(texts)
            result = [[float(v) for v in vec] for vec in vectors]
            if not result or len(result) != len(texts) or len(result[0]) != EMBEDDING_DIM:
                raise RuntimeError("Unexpected local MiniLM embedding shape.")
            self._ensure_embed_mode("local-minilm")
            return result
        except Exception as exc:
            logger.warning(
                "Local MiniLM embedding failed (%s); falling back to lexical-hash-384.",
                type(exc).__name__,
            )
            self._ensure_embed_mode("lexical-hash")
            return self._embed_lexical(texts)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings via HuggingFace Router, falling back to local MiniLM then lexical-hash."""
        if not texts:
            return []
        if self._embed_mode == "lexical-hash":
            return self._embed_lexical(texts)
        if not self._hf_token:
            if self._embed_mode == "local-minilm" and self._local_embedder is not None:
                return self._embed_local(texts)
            logger.info("HF_TOKEN not configured; using local MiniLM embeddings.")
            return self._embed_local(texts)
        url = HF_API_URL.format(model=self._embedding_model_name)
        headers = {"Authorization": f"Bearer {self._hf_token}"}

        batch_size = 32
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json={"inputs": batch},
                    timeout=60,
                )
            except requests.RequestException as exc:
                raise RuntimeError("Could not reach the embedding service. Try again later.") from exc
            if response.status_code in (401, 402, 403, 404, 429) or response.status_code >= 500:
                logger.warning(
                    "Hugging Face embedding request rejected (HTTP %s); falling back to local MiniLM.",
                    response.status_code,
                )
                return self._embed_local(texts)
            if response.status_code != 200:
                raise RuntimeError(
                    f'Hugging Face embedding request failed (HTTP {response.status_code}).'
                )
            try:
                result = response.json()
            except ValueError as exc:
                raise RuntimeError("Invalid embedding service response.") from exc
            if isinstance(result, list) and result and isinstance(result[0], (int, float)):
                result = [result]
            if not isinstance(result, list) or len(result) != len(batch):
                raise RuntimeError("Expected one embedding per text.")
            for vector in result:
                if isinstance(vector, list) and vector and isinstance(vector[0], list):
                    # Some inference providers return token-level vectors.
                    vector = [sum(col) / len(vector) for col in zip(*vector)]
                if (
                    not isinstance(vector, list)
                    or len(vector) != EMBEDDING_DIM
                    or not all(
                        isinstance(v, (int, float))
                        and not isinstance(v, bool)
                        and math.isfinite(v)
                        for v in vector
                    )
                ):
                    raise RuntimeError("Unexpected MiniLM embedding shape.")
                all_embeddings.append(vector)
        self._ensure_embed_mode("hf-minilm")
        return all_embeddings

    async def ingest_files(self, files: list[UploadFile]) -> dict[str, Any]:
        collection = self._get_collection()
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        skipped: list[str] = []

        for file in files:
            filename = Path(file.filename or 'uploaded-file').name
            payload = await file.read()
            if len(payload) > MAX_UPLOAD_BYTES:
                skipped.append(
                    f'{filename}: exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit'
                )
                continue
            try:
                text = self._extract_text(filename, payload)
            except Exception as exc:
                logger.warning('Skipping %s during ingestion: %s', filename, exc)
                skipped.append(f'{filename}: {exc}')
                continue

            clean_text = self._normalize_text(text)
            if not clean_text:
                skipped.append(f'{filename}: no extractable text')
                continue

            chunks = self._split_text(clean_text)
            source_id = self._source_id(filename, payload)
            file_type = Path(filename).suffix.lower().lstrip('.') or 'text'
            for index, chunk in enumerate(chunks):
                chunk_id = f'{source_id}:{index}:{uuid4().hex[:8]}'
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        'source_id': source_id,
                        'filename': filename,
                        'file_type': file_type,
                        'chunk_index': index,
                    }
                )

        if documents:
            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=self._embed(documents),
            )

        return {
            'files_processed': len(files) - len(skipped),
            'chunks_indexed': len(documents),
            'skipped_files': skipped,
            'message': 'Knowledge base updated' if documents else 'No chunks were indexed',
        }

    def _get_graph(self):
        """Lazy-load the LangGraph workflow."""
        if self._graph is not None:
            return self._graph
        try:
            from app.services.graph_workflow import build_rag_graph
            self._graph = build_rag_graph(
                retrieve_fn=self.retrieve,
                llm=self._llm,
                top_k=6,
                min_score_threshold=lambda: self.min_score_threshold,
            )
            logger.info('LangGraph RAG workflow initialized.')
        except ImportError:
            logger.warning('LangGraph not installed; falling back to direct RAG.')
            self._graph = None
        except Exception as exc:
            logger.warning('Failed to build LangGraph workflow: %s. Falling back.', exc)
            self._graph = None
        return self._graph

    def answer_question(self, question: str, top_k: int = 5) -> dict[str, Any]:
        if self._get_collection().count() == 0:
            return {
                'answer': (
                    'No documents are indexed yet. Upload a text-based file '
                    '(TXT, MD, PDF, DOCX, PPTX, XLSX, CSV, JSON, or code) and '
                    'click Index knowledge first.'
                ),
                'sources': [],
                'retrieval_count': 0,
            }

        graph = self._get_graph()
        if graph is not None:
            try:
                result = graph.invoke(
                    {
                        "question": question,
                        "top_k": top_k,
                        "sources": [],
                        "is_relevant": False,
                        "answer": "",
                    }
                )
                sources = result.get("sources", [])
                answer = result.get("answer", "")
                if answer:
                    return {
                        'answer': answer,
                        'sources': sources,
                        'retrieval_count': len(sources),
                    }
            except Exception as exc:
                logger.warning('LangGraph workflow failed: %s. Falling back to direct RAG.', exc)

        # Fallback: direct retrieval + LLM
        sources = self.retrieve(question, top_k=top_k)
        if not sources:
            return {
                'answer': 'No matching knowledge chunks found for your question.',
                'sources': [],
                'retrieval_count': 0,
            }
        answer = self._llm.answer_with_context(question, sources)
        return {
            'answer': answer,
            'sources': sources,
            'retrieval_count': len(sources),
        }

    def similar_problem(self, problem_text: str, top_k: int = 5) -> dict[str, Any]:
        return {'matches': self.retrieve(problem_text, top_k=top_k)}

    def stats(self) -> dict[str, Any]:
        return {
            'chunks': self._get_collection().count(),
            'embedding_model': self.embedding_model_name,
            'vector_store': 'ChromaDB',
        }

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []
        collection = self._get_collection()
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(
            query_embeddings=self._embed([query]),
            n_results=min(max(1, top_k), count),
            include=['documents', 'metadatas', 'distances'],
        )
        docs = result.get('documents', [[]])[0]
        metadatas = result.get('metadatas', [[]])[0]
        distances = result.get('distances', [[]])[0]
        chunks: list[dict[str, Any]] = []
        for doc, metadata, distance in zip(docs, metadatas, distances):
            try:
                dist_val = float(distance)
            except (TypeError, ValueError):
                logger.warning('Skipping chunk with non-numeric distance: %r', distance)
                continue
            if not math.isfinite(dist_val):
                logger.warning('Skipping chunk with non-finite distance: %r', distance)
                continue
            score = max(0.0, min(1.0, 1.0 - dist_val))
            chunks.append(
                {
                    'source_id': str(metadata.get('source_id', 'unknown')),
                    'filename': str(metadata.get('filename', 'unknown')),
                    'file_type': str(metadata.get('file_type', 'text')),
                    'chunk_index': int(metadata.get('chunk_index', 0)),
                    'text': doc,
                    'score': round(score, 4),
                }
            )
        return chunks

    def _extract_text(self, filename: str, payload: bytes) -> str:
        extension = Path(filename).suffix.lower()
        if extension == '.pdf':
            return self._extract_pdf(payload)
        if extension == '.docx':
            return self._extract_docx(payload)
        if extension == '.pptx':
            return self._extract_pptx(payload)
        if extension in {'.xlsx', '.xlsm'}:
            return self._extract_xlsx(payload)
        if extension == '.csv':
            return self._extract_csv(payload)
        if extension == '.json':
            return self._extract_json(payload)
        if extension in BINARY_UNSUPPORTED_EXTENSIONS:
            raise ValueError(
                f'unsupported binary file type {extension} '
                '(image files and scanned PDFs need OCR, which is not enabled)'
            )
        if b'\x00' in payload[:4096]:
            raise ValueError(
                f'unsupported binary file type {extension or "without extension"} '
                '(image files and scanned PDFs need OCR, which is not enabled)'
            )
        if extension in TEXT_EXTENSIONS or not extension:
            return self._decode_text(payload)
        try:
            return self._decode_text(payload)
        except UnicodeDecodeError as exc:
            raise ValueError(
                f'unsupported binary file type {extension or "without extension"} '
                '(image files and scanned PDFs need OCR, which is not enabled)'
            ) from exc

    def _extract_pdf(self, payload: bytes) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError('PDF support requires pypdf.') from exc
        reader = PdfReader(io.BytesIO(payload))
        return '\n\n'.join(page.extract_text() or '' for page in reader.pages)

    def _extract_docx(self, payload: bytes) -> str:
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError('DOCX support requires python-docx.') from exc
        document = Document(io.BytesIO(payload))
        return '\n'.join(paragraph.text for paragraph in document.paragraphs)

    def _extract_pptx(self, payload: bytes) -> str:
        try:
            from pptx import Presentation
        except ImportError as exc:
            raise RuntimeError('PPTX support requires python-pptx.') from exc
        deck = Presentation(io.BytesIO(payload))
        lines: list[str] = []
        for slide_index, slide in enumerate(deck.slides, start=1):
            lines.append(f'Slide {slide_index}')
            for shape in slide.shapes:
                if hasattr(shape, 'text') and shape.text:
                    lines.append(shape.text)
        return '\n'.join(lines)

    def _extract_xlsx(self, payload: bytes) -> str:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError('XLSX support requires openpyxl.') from exc
        workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
        rows: list[str] = []
        try:
            for sheet in workbook.worksheets:
                rows.append(f'Sheet: {sheet.title}')
                for row in sheet.iter_rows(values_only=True):
                    values = [str(cell) for cell in row if cell is not None]
                    if values:
                        rows.append(' | '.join(values))
        finally:
            workbook.close()
        return '\n'.join(rows)

    def _extract_csv(self, payload: bytes) -> str:
        text = self._decode_text(payload)
        reader = csv.reader(io.StringIO(text))
        return '\n'.join(' | '.join(row) for row in reader)

    def _extract_json(self, payload: bytes) -> str:
        parsed = json.loads(self._decode_text(payload))
        return json.dumps(parsed, indent=2, ensure_ascii=True)

    def _decode_text(self, payload: bytes) -> str:
        try:
            return payload.decode('utf-8')
        except UnicodeDecodeError:
            return payload.decode('latin-1')

    def _normalize_text(self, text: str) -> str:
        return '\n'.join(line.strip() for line in text.splitlines() if line.strip())

    def _source_id(self, filename: str, payload: bytes) -> str:
        digest = hashlib.sha256(payload).hexdigest()[:16]
        safe_name = hashlib.sha1(filename.encode('utf-8')).hexdigest()[:8]
        return f'{safe_name}-{digest}'
