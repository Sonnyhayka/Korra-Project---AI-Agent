import os
import tempfile

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("KORRA_DB_PATH", os.path.join(tempfile.gettempdir(), "korra_test_default.db"))
