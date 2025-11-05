SHELL = /bin/bash

# Variables
PYTHON = python3
PIP = pip3
DOCKER = docker
DOCKER_COMPOSE = docker-compose

# Project settings
PROJECT_NAME = self-improving-nn
DOCKER_IMAGE = $(PROJECT_NAME):latest

# Help target
.PHONY: help
help: ## Show this help message
	@echo "Available targets:"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# Development setup
.PHONY: install
install: ## Install the package in development mode
	$(PIP) install -e .

.PHONY: install-dev
install-dev: ## Install development dependencies
	$(PIP) install -e ".[dev]"

.PHONY: requirements
requirements: ## Install requirements
	$(PIP) install -r requirements.txt

# Code quality
.PHONY: format
format: ## Format code with black and isort
	black self_improving_nn/ scripts/ tests/
	isort self_improving_nn/ scripts/ tests/

.PHONY: lint
lint: ## Run linting checks
	flake8 self_improving_nn/ scripts/ tests/
	mypy self_improving_nn/

.PHONY: test
test: ## Run tests
	pytest tests/ -v --cov=self_improving_nn --cov-report=html

# Training commands
.PHONY: train-meta
train-meta: ## Train meta-learning model
	$(PYTHON) -m self_improving_nn.scripts.train --config-name=meta_learning

.PHONY: train-evolution
train-evolution: ## Run evolutionary training
	$(PYTHON) -m self_improving_nn.scripts.evolve --config-name=evolution

.PHONY: train-continual
train-continual: ## Train continual learning model
	$(PYTHON) -m self_improving_nn.scripts.continual_learning --config-name=continual_learning

.PHONY: train-cross-domain
train-cross-domain: ## Train cross-domain model
	$(PYTHON) -m self_improving_nn.scripts.cross_domain --config-name=cross_domain

# Evaluation and analysis
.PHONY: benchmark
benchmark: ## Run comprehensive benchmarks
	$(PYTHON) -m self_improving_nn.scripts.benchmark --config-name=evaluation

.PHONY: explain
explain: ## Generate model explanations
	$(PYTHON) -m self_improving_nn.scripts.explain --config-name=explainability

# Docker commands
.PHONY: docker-build
docker-build: ## Build Docker image
	$(DOCKER) build -t $(DOCKER_IMAGE) .

.PHONY: docker-run
docker-run: ## Run Docker container
	$(DOCKER) run -it --rm --gpus all -v $(PWD):/app $(DOCKER_IMAGE)

.PHONY: docker-compose-up
docker-compose-up: ## Start all services with docker-compose
	$(DOCKER_COMPOSE) up -d

.PHONY: docker-compose-down
docker-compose-down: ## Stop all services
	$(DOCKER_COMPOSE) down

.PHONY: docker-logs
docker-logs: ## Show docker-compose logs
	$(DOCKER_COMPOSE) logs -f

# Utilities
.PHONY: tensorboard
tensorboard: ## Start TensorBoard
	tensorboard --logdir=logs --host=0.0.0.0 --port=6006

.PHONY: jupyter
jupyter: ## Start Jupyter Lab
	jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

.PHONY: clean
clean: ## Clean generated files
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .coverage htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

.PHONY: clean-data
clean-data: ## Clean data and checkpoints (use with caution)
	rm -rf data/processed/
	rm -rf checkpoints/
	rm -rf logs/
	rm -rf results/

# Setup commands
.PHONY: setup
setup: install requirements ## Complete setup for development

.PHONY: setup-dev
setup-dev: install-dev ## Setup for development with all tools

# Data management
.PHONY: download-data
download-data: ## Download required datasets
	$(PYTHON) -c "from self_improving_nn.datasets import download_all_datasets; download_all_datasets()"

# Configuration management
.PHONY: validate-configs
validate-configs: ## Validate all configuration files
	$(PYTHON) -c "from self_improving_nn.utils.config import validate_all_configs; validate_all_configs()"

# Default target
.DEFAULT_GOAL := help
