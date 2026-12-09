.PHONY: sync train clean

sync:
	uv sync

train: sync
	uv run python -m src.train

clean:
	rm -rf models/artifacts
