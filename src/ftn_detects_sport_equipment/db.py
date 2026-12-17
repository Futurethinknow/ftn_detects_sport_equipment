"""Database connection pool and context managers.

A threaded psycopg2 pool checks connections on checkout and commits on
success or rolls back on failure in ``get_connection``.
The pool is bound to a DSN once via :func:`configure`.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Optional

import psycopg2
from psycopg2 import pool

logger = logging.getLogger(__name__)

_pool: Optional[pool.ThreadedConnectionPool] = None
_dsn: str = ""


def configure(dsn: str) -> None:
    """Bind the pool to ``dsn``; an existing pool on a different DSN is closed."""
    global _dsn
    if dsn != _dsn:
        close_pool()
    _dsn = dsn


def get_pool() -> pool.ThreadedConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        if not _dsn:
            raise RuntimeError("Database is not configured; call db.configure(DATABASE_URL) first")
        _pool = pool.ThreadedConnectionPool(minconn=1, maxconn=10, dsn=_dsn)
    return _pool


def _is_alive(conn) -> bool:
    if conn.closed:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        return True
    except psycopg2.Error:
        return False


@contextmanager
def get_connection():
    """Yield a healthy pooled connection; commit on success, rollback on error."""
    p = get_pool()
    conn = p.getconn()
    if not _is_alive(conn):
        logger.warning("Stale DB connection detected; rebuilding pool")
        try:
            p.putconn(conn, close=True)
        except Exception:
            pass
        close_pool()
        p = get_pool()
        conn = p.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except psycopg2.Error:
            pass
        raise
    finally:
        try:
            p.putconn(conn, close=bool(conn.closed))
        except Exception:
            pass


@contextmanager
def get_cursor():
    with get_connection() as conn:
        cur = conn.cursor()
        try:
            yield cur
        finally:
            cur.close()


def close_pool() -> None:
    global _pool
    if _pool is not None and not _pool.closed:
        _pool.closeall()
    _pool = None
