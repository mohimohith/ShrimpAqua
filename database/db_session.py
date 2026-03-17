"""
Database session management for the shrimp counting system.

This module provides PostgreSQL database connection management using SQLAlchemy ORM
with connection pooling, automatic reconnection, and FastAPI dependency injection support.
"""

import logging
import time
from contextlib import contextmanager
from typing import Generator
from urllib.parse import quote_plus

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError, DisconnectionError
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


class DatabaseManager:
    """
    Database connection manager for PostgreSQL with SQLAlchemy ORM.
    
    Provides connection pooling, automatic reconnection, and session management.
    """
    
    def __init__(self):
        """Initialize the database manager."""
        self.engine = None
        self.SessionLocal = None
        self._is_initialized = False
        
        logger.info("DatabaseManager initialized")
    
    def init_database(self) -> None:
        """
        Initialize database connection with PostgreSQL.
        
        Creates SQLAlchemy engine with connection pooling and session factory.
        """
        if self._is_initialized:
            logger.warning("Database already initialized")
            return
        
        try:
            # Build PostgreSQL connection string
            db_config = config.database
            
            # URL encode password to handle special characters
            password = quote_plus(db_config.password) if db_config.password else ""
            
            database_url = (
                f"postgresql://{db_config.username}:{password}@"
                f"{db_config.host}:{db_config.port}/{db_config.db_name}"
            )
            
            # Create SQLAlchemy engine with PostgreSQL-specific settings
            self.engine = create_engine(
                database_url,
                # Connection pooling settings
                poolclass=QueuePool,
                pool_size=db_config.pool_size,
                max_overflow=db_config.max_overflow,
                pool_timeout=db_config.pool_timeout,
                pool_recycle=db_config.pool_recycle,
                pool_pre_ping=True,  # Enable connection validation
                
                # PostgreSQL-specific settings
                connect_args={
                    "connect_timeout": db_config.connect_timeout,
                    "application_name": "shrimp_counting_api",
                    "options": "-c statement_timeout=30000"  # 30 second statement timeout
                },
                
                # Logging settings
                echo=db_config.echo,
                echo_pool=db_config.echo_pool
            )
            
            # Register event listeners for connection monitoring
            self._register_event_listeners()
            
            # Create session factory
            self.SessionLocal = sessionmaker(
                autocommit=False,
                autoflush=False,
                bind=self.engine
            )
            
            # Test connection
            self._test_connection()
            
            self._is_initialized = True
            logger.info(
                f"Database connection established: {db_config.host}:{db_config.port}/{db_config.db_name}"
            )
            logger.info(
                f"Connection pool: size={db_config.pool_size}, max_overflow={db_config.max_overflow}"
            )
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def _register_event_listeners(self) -> None:
        """Register SQLAlchemy event listeners for connection monitoring."""
        
        @event.listens_for(self.engine, "connect")
        def receive_connect(dbapi_connection, connection_record):
            """Handle new database connections."""
            logger.debug("New database connection established")
        
        @event.listens_for(self.engine, "close")
        def receive_close(dbapi_connection, connection_record):
            """Handle database connection closure."""
            logger.debug("Database connection closed")
        
        @event.listens_for(self.engine, "checkout")
        def receive_checkout(dbapi_connection, connection_record, connection_proxy):
            """Handle connection checkout from pool."""
            logger.debug("Connection checked out from pool")
        
        @event.listens_for(self.engine, "checkin")
        def receive_checkin(dbapi_connection, connection_record):
            """Handle connection checkin to pool."""
            logger.debug("Connection checked in to pool")
        
        @event.listens_for(self.engine, "engine_disposed")
        def receive_engine_disposed(engine):
            """Handle engine disposal."""
            logger.info("Database engine disposed")
    
    def _test_connection(self) -> None:
        """Test database connection."""
        try:
            with self.engine.connect() as connection:
                # Execute a simple query to test connection
                result = connection.execute(text("SELECT 1 as test"))
                test_value = result.scalar()
                
                if test_value == 1:
                    logger.info("Database connection test successful")
                else:
                    raise SQLAlchemyError("Database connection test failed")
                    
        except Exception as e:
            logger.error(f"Database connection test failed: {e}")
            raise
    
    def get_session(self) -> Session:
        """
        Get a database session.
        
        Returns:
            SQLAlchemy session instance
        """
        if not self._is_initialized:
            raise RuntimeError("Database not initialized. Call init_database() first.")
        
        return self.SessionLocal()
    
    @contextmanager
    def get_session_context(self) -> Generator[Session, None, None]:
        """
        Get a database session with context manager.
        
        Automatically handles session closing and error handling.
        
        Yields:
            SQLAlchemy session instance
        """
        session = self.get_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()
    
    def dispose(self) -> None:
        """Dispose of the database engine and close all connections."""
        if self.engine:
            self.engine.dispose()
            logger.info("Database engine disposed")
        self._is_initialized = False


# Global database manager instance
db_manager = DatabaseManager()


def get_db_session() -> Generator[Session, None, None]:
    """
    FastAPI dependency for database sessions.
    
    Provides database session for dependency injection in FastAPI endpoints.
    
    Yields:
        SQLAlchemy session instance
    """
    try:
        with db_manager.get_session_context() as session:
            yield session
    except Exception as e:
        logger.error(f"Database session dependency error: {e}")
        raise


def init_database() -> None:
    """Initialize the global database manager."""
    db_manager.init_database()


def dispose_database() -> None:
    """Dispose of the global database manager."""
    db_manager.dispose()


def health_check() -> dict:
    """
    Perform database health check.
    
    Returns:
        Health check results
    """
    try:
        if not db_manager._is_initialized:
            return {
                "status": "unhealthy",
                "error": "Database not initialized",
                "timestamp": time.time()
            }
        
        # Test connection
        with db_manager.engine.connect() as connection:
            # Get connection pool status
            pool_status = {
                "pool_size": db_manager.engine.pool.size(),
                "checked_in": db_manager.engine.pool.checkedin(),
                "checked_out": db_manager.engine.pool.checkedout(),
                "overflow": db_manager.engine.pool.overflow(),
                "invalid": db_manager.engine.pool.invalid()
            }
            
            # Test query
            result = connection.execute(text("SELECT version()"))
            postgres_version = result.scalar()
            
            return {
                "status": "healthy",
                "database": "PostgreSQL",
                "version": postgres_version,
                "pool_status": pool_status,
                "timestamp": time.time()
            }
            
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": time.time()
        }


# Database utility functions
def execute_raw_query(query: str, params: dict = None) -> any:
    """
    Execute a raw SQL query.
    
    Args:
        query: SQL query string
        params: Query parameters
        
    Returns:
        Query result
    """
    try:
        with db_manager.get_session_context() as session:
            if params:
                result = session.execute(text(query), params)
            else:
                result = session.execute(text(query))
            
            session.commit()
            return result
            
    except Exception as e:
        logger.error(f"Raw query execution failed: {query[:100]}... Error: {e}")
        raise


def get_connection_info() -> dict:
    """
    Get database connection information.
    
    Returns:
        Connection information
    """
    if not db_manager._is_initialized:
        return {"error": "Database not initialized"}
    
    db_config = config.database
    
    return {
        "host": db_config.host,
        "port": db_config.port,
        "database": db_config.db_name,
        "username": db_config.username,
        "pool_size": db_config.pool_size,
        "max_overflow": db_config.max_overflow,
        "pool_timeout": db_config.pool_timeout,
        "pool_recycle": db_config.pool_recycle,
        "connect_timeout": db_config.connect_timeout,
        "echo": db_config.echo,
        "echo_pool": db_config.echo_pool
    }


# Initialize database when module is imported
try:
    init_database()
except Exception as e:
    logger.error(f"Failed to initialize database on import: {e}")
    # Don't raise here to allow graceful degradation