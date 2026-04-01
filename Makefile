.PHONY: install clean run format eval eval-baseline eval-all setup dirs test

# Setup directories
dirs:
	mkdir -p data/raw data/processed data/checkpoints logs

# Install dependencies
install: dirs
	pip install -r requirements.txt

# Full setup
setup: install
	@echo "Setup complete! Run 'make run' to start the STaR loop."

# Clean generated files
clean:
	rm -rf logs/* data/processed/* data/checkpoints/* __pycache__ */__pycache__
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Run the full STaR pipeline
run: dirs
	python scripts/run_pipeline.py --config configs/config.yaml

# Format code
format:
	black src scripts

# Evaluation commands
eval-baseline:
	python scripts/eval.py --config configs/config.yaml --iter 0

eval-all:
	python scripts/eval.py --config configs/config.yaml --all

eval:
	@echo "Usage:"
	@echo "  make eval-baseline  - Evaluate baseline model"
	@echo "  make eval-all       - Evaluate all iterations"
	@echo "  make eval-iter N=1  - Evaluate specific iteration"

eval-iter:
	python scripts/eval.py --config configs/config.yaml --iter $(N)

# Quick test run (1 iteration, smaller batch)
test-run: dirs
	@echo "Running quick test with reduced settings..."
	python scripts/run_pipeline.py --config configs/config.yaml

# Test setup
test: dirs
	python scripts/test_setup.py

# Help
help:
	@echo "STaR Project Commands:"
	@echo "  make install     - Install dependencies and create directories"
	@echo "  make setup       - Full setup (install + dirs)"
	@echo "  make test        - Validate setup and dependencies"
	@echo "  make run         - Run the full STaR training loop"
	@echo "  make eval-baseline - Evaluate the baseline model"
	@echo "  make eval-all    - Evaluate all checkpoints"
	@echo "  make clean       - Remove generated files"
	@echo "  make format      - Format code with black"
