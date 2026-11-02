#!make
include .env
.PHONY: all install dvc-config format readme strip-notebook precommit test git-alias
SHELL = /bin/bash

all: install dvc-config strip-notebook git-alias precommit test

install:
	pixi install
	pixi install -e dev

dvc-config:
	pixi run dvc cache dir --local ${DVC_CACHE_DIR}.dvc/cache
	pixi run dvc config cache.shared group
	pixi run dvc config cache.type symlink

format:
	pixi run -e dev ruff check --fix src scripts deploy tests
	pixi run -e dev ruff format src scripts deploy tests

# Notebook outputs may hold patient data: strip them on commit (.gitattributes)
strip-notebook:
	git config filter.strip-notebook-output.clean 'pixi run -e dev jupyter nbconvert --ClearOutputPreprocessor.enabled=True --ClearMetadataPreprocessor.enabled=True --to=notebook --stdin --stdout --log-level=INFO'

precommit:
	pixi run -e dev pre-commit install
	pixi run -e dev pre-commit run --all-files

readme:
	pixi run python scripts/readme_stages.py

test:
	pixi run -e dev pytest tests

git-alias:
	git config --local alias.nicelog "log --decorate --graph --pretty=format:'%C(auto)%h%d %C(bold blue)%an %C(reset)%C(cyan)%ad%C(reset) %s' --date=format:'%Y-%m-%d %H:%M'"
