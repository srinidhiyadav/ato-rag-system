"""
Diagnose why the OPENAI_API_KEY being used doesn't match the one you put
in .env.

Prints, for the same Python process:
  - the value of OPENAI_API_KEY in os.environ BEFORE load_dotenv() (shell)
  - the raw value sitting in .env on disk
  - the value AFTER load_dotenv() (what ingest.py / debug_ingest.py see)
  - and which source "won".

By default, python-dotenv does NOT override variables already set in the
shell. So if you have `export OPENAI_API_KEY=...` in ~/.zshrc, that one
wins forever and your .env updates are silently ignored.
"""
from __future__ import annotations

import os
from pathlib import Path


def fingerprint(val: str | None) -> str:
    if val is None:
        return "<not set>"
    val_clean = val.strip()
    raw_len = len(val)
    clean_len = len(val_clean)
    note = ""
    if clean_len != raw_len:
        note = f"  (raw len {raw_len} -> stripped len {clean_len} — WHITESPACE!)"
    if clean_len <= 12:
        return f"{val_clean!r}  (length {clean_len}){note}"
    return f"{val_clean[:8]}...{val_clean[-4:]}  (length {clean_len}){note}"


def read_env_file(path: Path) -> str | None:
    """Return whatever OPENAI_API_KEY is set to in the .env file, raw."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("OPENAI_API_KEY"):
            # Strip "OPENAI_API_KEY=" and any quotes
            _, _, value = line.partition("=")
            value = value.strip()
            if value.startswith(('"', "'")) and value.endswith(value[0]):
                value = value[1:-1]
            return value
    return None


def main() -> None:
    here = Path(__file__).resolve().parent
    env_path = here / ".env"

    print("CWD                 :", Path.cwd())
    print("Script directory    :", here)
    print(".env path           :", env_path)
    print(".env exists         :", env_path.exists())
    print()

    shell_before = os.environ.get("OPENAI_API_KEY")
    print("BEFORE load_dotenv (shell env):")
    print("   ", fingerprint(shell_before))
    print()

    file_value = read_env_file(env_path)
    print("Value in .env file on disk:")
    print("   ", fingerprint(file_value))
    print()

    # Now actually run load_dotenv the way ingest.py does
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("python-dotenv is not installed in this interpreter.")
        return
    load_dotenv(env_path)
    after = os.environ.get("OPENAI_API_KEY")
    print("AFTER load_dotenv() (what ingest.py actually uses):")
    print("   ", fingerprint(after))
    print()

    # Verdict
    print("-" * 60)
    if shell_before and file_value and shell_before.strip() != file_value.strip():
        print("VERDICT: a different OPENAI_API_KEY is already exported in your")
        print("         shell. python-dotenv does NOT override it. So your .env")
        print("         update is being ignored.")
        print()
        print("Fix (run in the same terminal you use to run ingest.py):")
        print("    unset OPENAI_API_KEY")
        print("    python debug_env.py     # confirm AFTER value now matches .env")
        print("    python debug_ingest.py  # should pass step 3")
        print()
        print("To make this permanent, also remove any line like")
        print("    export OPENAI_API_KEY=...")
        print("from ~/.zshrc, ~/.bashrc, ~/.profile, or ~/.zshenv.")
    elif file_value is None:
        print("VERDICT: .env file is missing or has no OPENAI_API_KEY line.")
        print("         Create one with:")
        print("             OPENAI_API_KEY=sk-...your-new-key...")
    elif shell_before and shell_before.strip() == file_value.strip():
        print("VERDICT: .env and shell agree — same key everywhere.")
        print("         If OpenAI still says invalid_api_key, the key value")
        print("         itself is the problem: revoked, wrong project, or")
        print("         missing 'Embeddings' permission. Make a brand-new key")
        print("         on https://platform.openai.com/api-keys (with default")
        print("         'All' permissions), paste it into .env, then re-run.")
    else:
        print("VERDICT: only .env provides the key; load_dotenv picked it up.")
        print("         If OpenAI still says invalid_api_key, the key value")
        print("         itself is the problem. See note above.")


if __name__ == "__main__":
    main()
