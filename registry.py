"""A small file-based model registry with a promotion gate and rollback."""
import json
from pathlib import Path

import joblib

MIN_SAVING = .02      # challenger must be at least 2% cheaper
MAX_RECALL_LOSS = .02


def passes_gate(challenger, champion):
    """Both results must come from the same evaluation rows."""
    return (challenger["cost"] <= champion["cost"] * (1 - MIN_SAVING)
            and challenger["recall"] >= champion["recall"] - MAX_RECALL_LOSS)


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.json"
        self.state = (json.loads(self.index.read_text()) if self.index.exists()
                      else dict(versions=[], champions=[]))

    def _save(self):
        temp = self.index.with_suffix(".tmp")
        temp.write_text(json.dumps(self.state, indent=2))
        temp.replace(self.index)  # atomic, so a crash never leaves half a file

    def register(self, bundle, info):
        version = len(self.state["versions"]) + 1
        joblib.dump(bundle, self.root / f"v{version:03d}.joblib")
        self.state["versions"].append(dict(version=version, **info))
        self._save()
        return version

    def promote(self, version):
        if not 1 <= version <= len(self.state["versions"]):
            raise ValueError("Unknown version")
        self.state["champions"].append(version)
        self._save()

    def rollback(self):
        if len(self.state["champions"]) < 2:
            raise ValueError("No earlier champion to return to")
        self.state["champions"].pop()
        self._save()
        return self.champion_version()

    def champion_version(self):
        if not self.state["champions"]:
            raise ValueError("No champion yet")
        return self.state["champions"][-1]

    def champion(self):
        # joblib can run code when loading. Only open a registry you created.
        return joblib.load(self.root / f"v{self.champion_version():03d}.joblib")
