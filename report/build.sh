#!/usr/bin/env bash
set -euo pipefail

REPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$REPORT_DIR/.." && pwd)"

RUN_PLOTS=1
RUN_PDF=1

usage() {
    cat <<EOF
Usage: $(basename "$0") [--plots-only | --pdf-only]

Regenerates the report figures and compiles report/main.pdf.

Options:
  --plots-only   Only regenerate the plots in report/figures/
  --pdf-only     Only compile report/main.tex into report/main.pdf
  -h, --help     Show this help message

Environment:
  PYTHON         Python interpreter to use for plotting scripts
EOF
}

for arg in "$@"; do
    case "$arg" in
        --plots-only) RUN_PDF=0 ;;
        --pdf-only)   RUN_PLOTS=0 ;;
        -h|--help)    usage; exit 0 ;;
        *)
            echo "Unknown option: $arg" >&2
            usage >&2
            exit 1
            ;;
    esac
done

resolve_python() {
    if [[ -n "${PYTHON:-}" ]]; then
        echo "$PYTHON"
        return
    fi
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        echo "$REPO_ROOT/.venv/bin/python"
        return
    fi
    if command -v python3 >/dev/null 2>&1 && python3 -c "import matplotlib, pandas, numpy, scipy" 2>/dev/null; then
        echo "python3"
        return
    fi
    if command -v uv >/dev/null 2>&1; then
        echo "uv run --with matplotlib --with pandas --with numpy --with scipy python3"
        return
    fi
    echo "python3"
}

if [[ "$RUN_PLOTS" -eq 1 ]]; then
    PY_CMD="$(resolve_python)"
    echo "==> Regenerating report plots (using: $PY_CMD)"
    (
        cd "$REPO_ROOT"
        for script in \
            report/scripts/plot_core_and_activation.py \
            report/scripts/plot_ablation_and_kl.py \
            report/scripts/plot_benchmarl.py \
            report/scripts/plot_simple_tag.py
        do
            echo "  -> $script"
            $PY_CMD "$script"
        done
    )
fi

if [[ "$RUN_PDF" -eq 1 ]]; then
    echo "==> Compiling report/main.pdf"
    (
        cd "$REPORT_DIR"
        pdflatex -interaction=nonstopmode -halt-on-error main.tex
        bibtex main
        pdflatex -interaction=nonstopmode -halt-on-error main.tex
        pdflatex -interaction=nonstopmode -halt-on-error main.tex
    )
    echo "==> Built $REPORT_DIR/main.pdf"
fi
