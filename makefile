#!make
include .env
.PHONY: all install format test initialize strip-notebook precommit clean-all
SHELL = /bin/bash

# Default behavior
all: install dvc-config format strip-notebook git-alias precommit test 

install: 
	pixi install

dvc-config:
	pixi run dvc cache dir --local ${DVC_CACHE_DIR}.dvc/cache
	pixi run dvc config cache.shared group
	pixi run dvc config cache.type symlink
	
format:
	pixi run isort src tests
	pixi run black src tests

strip-notebook:
	pixi run git config filter.strip-notebook-output.clean 'jupyter nbconvert --ClearOutputPreprocessor.enabled=True --ClearMetadataPreprocessor.enabled=True --to=notebook --stdin --stdout --log-level=INFO'

precommit:
	pixi run pre-commit uninstall
	pixi run pre-commit install
	pixi run pre-commit run --all-files

test:
	pixi run pytest tests

git-alias:
	git config --local alias.nicelog "log --all --decorate --graph --pretty=format:'%C(auto)%h%d %C(bold blue)%an %C(reset)%C(cyan)%ad%C(reset) %s' --date=format:'%Y-%m-%d %H:%M'"

