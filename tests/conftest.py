import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
# Tests never depend on downloading a model: force the offline embedder.
os.environ["FORGE_EMBEDDING_BACKEND"] = "hashing"
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

EXAMPLES = ROOT / "examples"


@pytest.fixture(scope="session", autouse=True)
def demo_inputs():
    if not (EXAMPLES / "hr_policy" / "docs" / "leave_policy.pdf").is_file():
        import runpy

        runpy.run_path(str(ROOT / "scripts" / "make_demo_docs.py"), run_name="__main__")
    return EXAMPLES


@pytest.fixture
def settings_offline(tmp_path):
    from forgeai.config import Settings

    s = Settings()
    s.embedding_backend = "hashing"
    s.runs_dir = tmp_path / "runs"
    return s


@pytest.fixture
def hr_kb(tmp_path, demo_inputs):
    from forgeai.generator import choose_chunking
    from forgeai.ingestion import load_folder
    from forgeai.models import RetrievalConfig
    from forgeai.retrieval import KnowledgeBase

    docs = load_folder(demo_inputs / "hr_policy" / "docs")
    kb = KnowledgeBase(tmp_path / "kb", "hr_test", RetrievalConfig(embedding_model="x", embedding_backend="hashing"))
    kb.build(docs, choose_chunking(docs))
    return kb, docs
