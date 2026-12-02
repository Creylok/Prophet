"""Command line: `serve`, `migrate`, `set-password`, `chat`, `backup`, `restore`, `check-key`."""

import argparse
from pathlib import Path

from prophet.config import load_settings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="prophet")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the core and Omniscient")
    mg = sub.add_parser("migrate", help="apply pending schema migrations")
    mg.add_argument(
        "--backup-to",
        type=Path,
        help="back the database up into this folder first, when there is something to apply",
    )
    sub.add_parser("set-password", help="set the Omniscient password")
    chat = sub.add_parser("chat", help="talk to Prophet from the terminal")
    chat.add_argument("--url", default="http://127.0.0.1:8770", help="the Prophet core")
    bk = sub.add_parser("backup", help="dump the database into a folder, keep the newest N")
    bk.add_argument("--out", required=True, type=Path, help="folder for the backups")
    bk.add_argument("--keep", type=int, default=14, help="how many to keep (default 14)")
    rs = sub.add_parser("restore", help="restore a backup into a new, empty database")
    rs.add_argument("dump", type=Path, help="a prophet-*.dump file")
    rs.add_argument("--into", required=True, help="URL of the empty target database")
    sub.add_parser("check-key", help="check that the key opens the stored secrets")
    args = parser.parse_args(argv)

    if args.command in ("backup", "restore"):
        from prophet.backup import BackupError, backup, restore

        try:
            if args.command == "restore":
                restore(args.dump, args.into)
                print(f"restored {args.dump.name}")
            else:
                dump = backup(load_settings().database_url, args.out, args.keep)
                print(f"backup: {dump} ({dump.stat().st_size // 1024} KB)")
        except BackupError as e:
            raise SystemExit(f"prophet {args.command}: {e}") from None
        return

    if args.command == "check-key":
        from prophet.vault import VaultError, check_key

        settings = load_settings()
        try:
            stored, opened = check_key(settings.database_url, settings.key_file)
        except VaultError as e:
            raise SystemExit(f"prophet check-key: {e}") from None
        if opened < stored:
            raise SystemExit(
                f"prophet check-key: {settings.key_file} opens {opened} of {stored} stored"
                " secrets; copy the key of the machine the backup came from"
            )
        print(f"key: opens all {stored} stored secrets")
        return

    if args.command == "chat":
        from prophet.chat_cli import run

        run(args.url)
        return

    settings = load_settings()
    if args.command == "migrate":
        from prophet.migrate import migrate, pending

        if args.backup_to and pending(settings.database_url):
            from prophet.backup import BackupError, backup

            try:
                dump = backup(settings.database_url, args.backup_to, keep=14)
            except BackupError as e:
                raise SystemExit(f"prophet migrate: no backup, nothing applied: {e}") from None
            print(f"backup before migrating: {dump}")
        applied = migrate(settings.database_url)
        print(f"applied: {applied}" if applied else "schema is up to date")
    elif args.command == "set-password":
        import getpass

        from prophet.auth import set_password

        password = getpass.getpass("New password: ")
        if password != getpass.getpass("Again: "):
            raise SystemExit("the passwords do not match")
        set_password(settings.database_url, password)
        print("password saved; every browser has been signed out")
    elif args.command == "serve":
        import uvicorn

        from prophet.app import create_app

        uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
