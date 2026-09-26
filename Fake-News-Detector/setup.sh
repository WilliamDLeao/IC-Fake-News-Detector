#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  INSTALAÇÃO DE DEPENDÊNCIAS - FAKE NEWS DETECTOR"
echo "============================================================"
echo ""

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

$PYTHON_CMD install_dependencies.py
