"""Local wiring for one or more independent requests in the same process."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from scripts.prepare_models import snapshot_path
from src.agent.graph import GraphAssistant
from src.agent.nodes import Nodes
from src.config import Settings
from src.contracts import Filters
from src.models.embedder import QwenEmbedder
from src.models.occ_agent import OCCPlanner
from src.models.occ_rag import OCCRag
from src.models.occ_runtime import OccSession, occ_session
from src.retrieval.artifacts import load_index, read_corpus
from src.tools.dispatch import ToolDispatcher
from src.tools.sql_search import SQLiteSearch


class SessionBackend:
    def __init__(self, session: OccSession, snapshot: Path, *, quantized: bool):
        self.session = session
        self.snapshot = snapshot
        self.quantized = quantized

    def _active(self):
        return self.session.activate(self.snapshot, quantized=self.quantized)

    @property
    def tokenizer(self):
        return self._active().tokenizer

    @property
    def model_max_tokens(self):
        return self._active().model_max_tokens

    def complete(self, messages, **kwargs):
        runtime = self._active()
        try:
            return runtime.complete(messages, **kwargs)
        finally:
            if runtime.last_metrics:
                self.session.events.append(dict(model="agent" if self.quantized else "rag",
                                                **asdict(runtime.last_metrics)))


@contextmanager
def local_assistant(settings: Settings = Settings()):
    data = settings.data_dir
    snapshots = {name: snapshot_path(settings.models_dir, name) for name in ("embedder", "agent", "rag")}
    corpus = read_corpus(data / "papers.jsonl", data / "corpus.json")
    store = SQLiteSearch(data / "papers.sqlite", expected_corpus=corpus.identity)
    if store.matching_doc_ids(Filters()) != frozenset(p.doc_id for p in corpus.papers):
        raise ValueError("SQLite document identifiers do not match")
    embedder = QwenEmbedder(snapshots["embedder"], device="cpu", max_tokens=settings.max_document_tokens)
    index = load_index(data / "indices", corpus, embedder, settings.retrieval)
    with occ_session() as session:
        planner = OCCPlanner(SessionBackend(session, snapshots["agent"], quantized=True), themes=store.themes)
        rag = OCCRag(SessionBackend(session, snapshots["rag"], quantized=False), settings=settings)
        nodes = Nodes(planner, rag, ToolDispatcher(index, store), store.themes, settings)
        versions = dict(corpus=asdict(index.corpus), index_version=index.index_version,
                        models={key: path.name for key, path in snapshots.items()},
                        gpu=session.torch.cuda.get_device_name())
        yield GraphAssistant(nodes, index.corpus, index.index_version), versions, session.events
