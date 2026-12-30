from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from app.config import settings

engine_options = {"pool_pre_ping": True}
if settings.database_url.startswith("sqlite"):
    engine_options["connect_args"] = {"check_same_thread": False}
else:
    engine_options.update({
        "pool_recycle": 300,
        # The API, collection scheduler, durable training worker and history
        # complement run concurrently on this single Render service.
        "pool_size": 5,
        "max_overflow": 5,
        "pool_timeout": 60,
        "pool_use_lifo": True,
        "connect_args": {"connect_timeout": 10},
    })
engine = create_engine(settings.database_url, **engine_options)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

class Base(DeclarativeBase):
    pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
