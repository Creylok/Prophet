"""Entry point for `uvicorn --factory prophet.dev:app --reload` in `make dev`."""

from prophet.app import create_app
from prophet.config import load_settings


def app():
    return create_app(load_settings())
