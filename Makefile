IMAGE ?= prism:1.0.0

.PHONY: run build test local local-test sample clean

## One command: build the image and run the end-to-end benchmark (writes ./output)
run: build
	docker run --rm -v "$(CURDIR)/output:/app/output" $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Full invariant / edge-case / adversarial suite inside the container
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest

## Without Docker (Python 3.12 + pinned deps)
local:
	PYTHONPATH=src python -m prism run --out output

local-test:
	python -m pytest

sample:
	PYTHONPATH=src python -m prism sample --out data/sample

clean:
	rm -rf output .pytest_cache
