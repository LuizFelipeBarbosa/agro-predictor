"""SQLite setup for the web labeler."""

from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from agro_predictor import config
from agro_predictor.labeler.models import Base

DEFAULT_DB_PATH = config.PROJECT_ROOT / "data" / "labeler" / "labeler.sqlite"


def get_engine(db_path: Path = DEFAULT_DB_PATH) -> Engine:
    """Create a SQLite engine with foreign-key enforcement enabled."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create missing labeler tables and indexes."""
    Base.metadata.create_all(engine)
    for table in Base.metadata.sorted_tables:
        for index in table.indexes:
            index.create(engine, checkfirst=True)


def session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return sessions bound to the labeler database."""
    return sessionmaker(engine, expire_on_commit=False)
