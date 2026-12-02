DEV_DB := postgresql://postgres:postgres@localhost:5432/prophet

.PHONY: dev db test lint fmt ci css soul

# Start Postgres in Docker, apply migrations, run the core with auto-reload.
# HOST=0.0.0.0 lets nodes on other machines reach the dev core (sign-in still applies).
# Auto-reload watches only our own code with watchfiles (a dev dependency): without it
# uvicorn polls every file under the repo, .venv included, and burns CPU when idle.
# Open WebSockets (nodes, browser tabs) never close by themselves, so a reload
# or Ctrl+C waits at most 3 s for them instead of hanging.
HOST ?= 127.0.0.1

dev: db
	PROPHET_DATABASE_URL=$(DEV_DB) uv run prophet migrate
	PROPHET_DATABASE_URL=$(DEV_DB) uv run uvicorn --factory prophet.dev:app --reload --reload-dir src --reload-dir node/src --timeout-graceful-shutdown 3 --host $(HOST) --port 8770

db:
	docker compose -f compose.dev.yaml up -d --wait

test: db
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

ci: lint test

# Rebuild Omniscient's CSS after changing classes in index.html or app.src.css.
css:
	npm ci --silent
	npx tailwindcss -i src/prophet/web/app.src.css -o src/prophet/web/app.css --minify

# Rebuild Soul's script (the 3D memory graph page) after changing src/prophet/web/soul/.
# three.js is bundled in: the browser loads nothing from the network.
soul:
	npm ci --silent
	npx esbuild src/prophet/web/soul/main.js --bundle --format=esm --minify --legal-comments=eof --target=es2020 --log-level=warning --outfile=src/prophet/web/soul.js
	node --test 'src/prophet/web/soul/*.test.js'
