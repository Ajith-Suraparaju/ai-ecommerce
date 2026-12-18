export PYTHONPATH := src

.PHONY: install sample bootstrap api ui mcp test lint finetune-smoke docker

install:
	pip install -r requirements.txt

sample:            ## synthetic data with the same schema (for CI / demos)
	python scripts/generate_sample_data.py --out data/raw --orders 6000

bootstrap:         ## validate data, train models, build RAG index
	python scripts/bootstrap.py

api:
	uvicorn ecomai.api.main:app --reload --app-dir src --port 8000

ui:
	streamlit run ui/app.py

mcp:
	python -m ecomai.mcp_server.server

test:
	pytest -q

lint:
	ruff check src tests

finetune-smoke:
	python -m ecomai.finetune.lora_classifier --smoke && python -m ecomai.finetune.sft_generator --smoke

docker:
	docker compose up --build
