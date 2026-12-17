from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from sentinelvision.db.session import alembic_dir, run_migrations


def test_upgrade_downgrade_roundtrip(tmp_path):
    url = f"sqlite:///{tmp_path / 'm.db'}"
    run_migrations(url)
    tables = set(inspect(create_engine(url)).get_table_names())
    assert {"users", "user_sessions", "cameras", "incidents", "audit_logs", "system_settings"} <= tables
    cfg = Config()
    cfg.set_main_option("script_location", str(alembic_dir()))
    cfg.set_main_option("sqlalchemy.url", url)
    command.downgrade(cfg, "base")
    assert set(inspect(create_engine(url)).get_table_names()) <= {"alembic_version"}
    command.upgrade(cfg, "head")
    run_migrations(url)  # idempotent


def test_models_match_migrations(tmp_path):
    """Autogenerate must find no differences between ORM models and the migrated schema."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from sentinelvision.db.models import Base

    url = f"sqlite:///{tmp_path / 'm.db'}"
    run_migrations(url)
    with create_engine(url).connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []
