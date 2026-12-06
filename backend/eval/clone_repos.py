"""
Clone open-source repos for Phase 5 evaluation.
Idempotent — skips repos that are already cloned.

Usage:
    python eval/clone_repos.py
"""

import os
import subprocess
import json

REPOS_DIR = os.path.join(os.path.dirname(__file__), "benchmark_data", "repos")
REPOS_FILE = os.path.join(os.path.dirname(__file__), "benchmark_data", "repos.json")


def clone_repos():
    """Clone all repos listed in repos.json."""
    with open(REPOS_FILE, "r") as f:
        repos = json.load(f)

    os.makedirs(REPOS_DIR, exist_ok=True)

    for repo in repos["repos"]:
        name = repo["name"]

        # Handle local repos (not cloned from GitHub)
        if "local_path" in repo:
            local = repo["local_path"]
            if os.path.isdir(local):
                print(f"  ✓ {name} — local repo at {local}")
            else:
                print(f"  ✗ {name} — local path not found: {local}")
            continue

        url = repo["clone_url"]
        target = os.path.join(REPOS_DIR, name)

        if os.path.isdir(target):
            print(f"  ✓ {name} — already cloned at {target}")
            continue

        print(f"  ↓ Cloning {name} from {url}...")
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", url, target],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode == 0:
                print(f"  ✓ {name} — cloned successfully")
            else:
                print(f"  ✗ {name} — clone failed: {result.stderr}")
        except subprocess.TimeoutExpired:
            print(f"  ✗ {name} — clone timed out (120s)")
        except FileNotFoundError:
            print(f"  ✗ git not found — is Git installed?")
            return False

    return True


if __name__ == "__main__":
    print("Cloning evaluation repos...")
    clone_repos()
    print("\nDone.")
