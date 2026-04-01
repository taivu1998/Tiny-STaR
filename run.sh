#!/bin/bash
# STaR Training Pipeline Runner
# Usage: ./run.sh [command]
#
# Commands:
#   install     - Install dependencies
#   run         - Run the full STaR loop
#   eval        - Evaluate all checkpoints
#   eval-base   - Evaluate baseline only
#   clean       - Clean generated files
#   help        - Show this help message

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
CONFIG="configs/config.yaml"

print_header() {
    echo -e "${GREEN}======================================${NC}"
    echo -e "${GREEN}$1${NC}"
    echo -e "${GREEN}======================================${NC}"
}

print_warning() {
    echo -e "${YELLOW}WARNING: $1${NC}"
}

print_error() {
    echo -e "${RED}ERROR: $1${NC}"
}

# Create directories
setup_dirs() {
    echo "Creating directories..."
    mkdir -p data/raw data/processed data/checkpoints logs
}

# Check if dependencies are installed
check_deps() {
    if ! python -c "import vllm" 2>/dev/null; then
        print_warning "vLLM not installed. Run './run.sh install' first."
        return 1
    fi
    if ! python -c "import unsloth" 2>/dev/null; then
        print_warning "Unsloth not installed. Run './run.sh install' first."
        return 1
    fi
    return 0
}

# Main commands
case "${1:-help}" in
    install)
        print_header "Installing Dependencies"
        setup_dirs
        pip install -r requirements.txt
        echo -e "${GREEN}Installation complete!${NC}"
        ;;

    run)
        print_header "Running STaR Training Loop"
        setup_dirs
        if ! check_deps; then
            exit 1
        fi
        python scripts/run_pipeline.py --config "$CONFIG"
        echo -e "${GREEN}Training complete!${NC}"
        ;;

    eval)
        print_header "Evaluating All Checkpoints"
        if ! check_deps; then
            exit 1
        fi
        python scripts/eval.py --config "$CONFIG" --all
        ;;

    eval-base|eval-baseline)
        print_header "Evaluating Baseline Model"
        if ! check_deps; then
            exit 1
        fi
        python scripts/eval.py --config "$CONFIG" --iter 0
        ;;

    eval-iter)
        if [ -z "$2" ]; then
            print_error "Please specify iteration number: ./run.sh eval-iter 1"
            exit 1
        fi
        print_header "Evaluating Iteration $2"
        python scripts/eval.py --config "$CONFIG" --iter "$2"
        ;;

    clean)
        print_header "Cleaning Generated Files"
        rm -rf data/processed/* data/checkpoints/* logs/* __pycache__ */__pycache__
        find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
        find . -type f -name "*.pyc" -delete 2>/dev/null || true
        echo -e "${GREEN}Cleaned!${NC}"
        ;;

    test)
        print_header "Running Quick Test"
        setup_dirs
        echo "Testing imports..."
        python -c "
from src.utils import extract_answer, is_equivalent
from src.dataset import GSM8KDataset
from src.prompt_templates import apply_template
from src.config_parser import load_config
print('All imports successful!')
"
        echo -e "${GREEN}Test passed!${NC}"
        ;;

    help|*)
        echo "STaR Training Pipeline"
        echo ""
        echo "Usage: ./run.sh [command]"
        echo ""
        echo "Commands:"
        echo "  install      Install dependencies and create directories"
        echo "  run          Run the full STaR training loop"
        echo "  eval         Evaluate all checkpoints (baseline + iterations)"
        echo "  eval-base    Evaluate baseline model only"
        echo "  eval-iter N  Evaluate specific iteration N"
        echo "  clean        Remove generated files"
        echo "  test         Test that all imports work"
        echo "  help         Show this help message"
        echo ""
        echo "Example workflow:"
        echo "  1. ./run.sh install    # Install dependencies"
        echo "  2. ./run.sh eval-base  # Get baseline accuracy"
        echo "  3. ./run.sh run        # Run STaR training"
        echo "  4. ./run.sh eval       # Evaluate all iterations"
        ;;
esac
