"""Local account setup/recovery: python -m webapp.auth_cli create-admin USERNAME."""

from __future__ import annotations

import argparse
import getpass
import os
import sqlite3
import sys
from pathlib import Path

from webapp.auth_store import AuthStore, DEFAULT_AUTH_DB_PATH


def main(argv: list[str] | None = None) -> int:
    """Prompt privately for a password and bootstrap or recover a local account."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create-admin", "reset-password"))
    parser.add_argument("username")
    args = parser.parse_args(argv)
    try:
        password = getpass.getpass("New password (at least 12 characters): ")
        if password != getpass.getpass("Confirm password: "):
            raise ValueError("Passwords do not match.")
        store = AuthStore(
            Path(os.environ.get("POWDER_AUTH_DB", str(DEFAULT_AUTH_DB_PATH)))
        )
        if args.command == "create-admin":
            store.create_first_admin(args.username, password)
        else:
            user = next(
                (
                    user
                    for user in store.list_users()
                    if user["username"] == args.username.strip().lower()
                ),
                None,
            )
            if user is None:
                raise ValueError("User not found.")
            store.reset_password(user["id"], password)
        print(
            "Account created."
            if args.command == "create-admin"
            else "Password reset; existing logins revoked."
        )
        return 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(f"Account setup failed: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Account setup cancelled.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
