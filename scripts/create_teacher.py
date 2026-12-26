from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

from app.auth_service import AuthService  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db import SupabaseDB  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the first teacher account.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--email", required=True)
    args = parser.parse_args()
    settings = get_settings()
    password = getpass.getpass("Password (at least 8 characters): ")
    try:
        db = SupabaseDB(settings.supabase_url, settings.supabase_service_role_key)
        user = AuthService(db).create_teacher(args.name, args.email, password)
    except Exception as exc:
        print(f"Could not create teacher: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"Created teacher {user['name']} ({user['email']}), id={user['id']}")


if __name__ == "__main__":
    main()
