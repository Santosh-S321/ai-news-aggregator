from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def get_engine():
    return create_engine(
        get_settings().sqlalchemy_url,
        pool_pre_ping=True,  # replace a dead pooled connection before using it
        pool_recycle=240,  # never reuse a connection older than 4 minutes
        connect_args={
            # TCP keepalives stop a hosted database (or the network) from silently
            # dropping a connection that is idle while we wait on the LLM or SMTP
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        },
    )


@lru_cache
def _session_factory():
    return sessionmaker(get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = _session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()