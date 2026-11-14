#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  INSTALAÇÃO DE DEPENDÊNCIAS - FAKE NEWS DETECTOR"
echo "============================================================"
echo ""

<<<<<<< HEAD
=======
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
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

<<<<<<< HEAD
$PYTHON_CMD install_dependencies.py
=======
"$PYTHON_CMD" "$DIR/install_dependencies.py"
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
