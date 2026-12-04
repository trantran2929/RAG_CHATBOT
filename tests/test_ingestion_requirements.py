import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINTS = ("modules.ingestion.scheduler", "modules.ingestion.loader", "modules.ML.forecast.pipeline")
# Tên import → tên gói pip; gói kéo theo gián tiếp ghi None.
PACKAGE_OF = {
    "bs4": "beautifulsoup4", "dotenv": "python-dotenv", "huggingface_hub": "huggingface-hub",
    "qdrant_client": "qdrant-client", "sentence_transformers": "sentence-transformers",
    "torch": None, "urllib3": None,  # qua sentence-transformers / requests
}


def _third_party_imports():
    seen, found, stack = set(), set(), list(ENTRYPOINTS)
    while stack:
        module = stack.pop()
        if module in seen:
            continue
        seen.add(module)
        path = ROOT / (module.replace(".", "/") + ".py")
        if not path.exists():
            path = ROOT / module.replace(".", "/") / "__init__.py"
            if not path.exists():
                continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
            for name in names:
                if name.startswith("modules"):
                    stack.append(name)
                elif name.split(".")[0] not in sys.stdlib_module_names:
                    found.add(name.split(".")[0])
    return found


class IngestionRequirementsTests(unittest.TestCase):
    def test_ingestion_requirements_cover_imports_and_skip_heavy_packages(self):
        text = (ROOT / "requirements-ingestion.txt").read_text(encoding="utf-8")
        packages = {
            re.split(r"[<>=\[ ]", line.strip())[0].lower()
            for line in text.splitlines() if line.strip() and not line.startswith("#")
        }
        for module in _third_party_imports():
            package = PACKAGE_OF.get(module, module)
            if package is not None:
                self.assertIn(package.lower(), packages, f"thiếu gói cho import {module}")
        for heavy in ("unsloth", "bitsandbytes", "timm", "streamlit", "xformers"):
            self.assertNotIn(heavy, packages)
        dockerfile = (ROOT / "modules/ingestion/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("requirements-ingestion.txt", dockerfile)


if __name__ == "__main__":
    unittest.main()
