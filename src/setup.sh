#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  INSTALAÇÃO DE DEPENDÊNCIAS - FAKE NEWS DETECTOR"
echo "============================================================"
echo ""

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v python3 &> /dev/null
then
    if ! command -v python &> /dev/null
    then
        echo "❌ [ERRO] Python não foi encontrado."
        exit 1
    else
        PYTHON_CMD=python
    fi
else
    PYTHON_CMD=python3
fi

"$PYTHON_CMD" "$DIR/install_dependencies.py"
