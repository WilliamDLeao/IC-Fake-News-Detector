import os
import sys
import subprocess

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

def run_command(command, cwd=None):
    print(f"⚙️ Executando: {' '.join(command)}")
    result = subprocess.run(command, cwd=cwd)
    if result.returncode != 0:
        print(f"❌ Erro ao executar: {' '.join(command)}")
        sys.exit(result.returncode)

def main():
    print("=" * 60)
    print("📦 GERENCIADOR DE AMBIENTE VIRTUAL E DEPENDÊNCIAS")
    print("   FAKE NEWS DETECTOR (SimHash + SVD/Embedding + MLP)")
    print("=" * 60)

    # Identificar diretórios do projeto
    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(src_dir, ".."))
    venv_dir = os.path.join(project_root, ".venv")
    requirements_path = os.path.join(src_dir, "requirements.txt")

    # 1. Criação do Ambiente Virtual (.venv) se não existir
    if not os.path.exists(venv_dir):
        print(f"\n[1/4] Criando ambiente virtual (.venv) em:\n      {venv_dir}...")
        run_command([sys.executable, "-m", "venv", venv_dir])
        print("✅ Ambiente virtual (.venv) criado com sucesso!")
    else:
        print(f"\n[1/4] Ambiente virtual (.venv) existente encontrado em:\n      {venv_dir}")

    # Determinar executável do python dentro da venv
    if os.name == 'nt':
        venv_python = os.path.join(venv_dir, "Scripts", "python.exe")
    else:
        venv_python = os.path.join(venv_dir, "bin", "python")

    if not os.path.exists(venv_python):
        print(f"⚠️ Executável do venv não encontrado em {venv_python}. Recriando .venv...")
        run_command([sys.executable, "-m", "venv", "--clear", venv_dir])

    # 2. Atualizar pip dentro do venv
    print("\n[2/4] Atualizando pip no ambiente virtual...")
    run_command([venv_python, "-m", "pip", "install", "--upgrade", "pip"])

    # 3. Instalar dependências no venv
    print(f"\n[3/4] Instalando pacotes de {requirements_path}...")
    run_command([venv_python, "-m", "pip", "install", "-r", requirements_path])

    # 4. Validar importações usando o python do venv
    print("\n[4/4] Validando ambiente e módulos instalados...")
    validation_script = (
        "import numpy as np; import scipy; import sklearn; "
        "import sys; sys.path.insert(0, r'" + src_dir + "'); "
        "from news_normalizer import NewsNormalizer; "
        "from fingerprintgenerator import FingerprintGenerator; "
        "from embedding_generator import EmbeddingGenerator; "
        "from mlp_model import NewsMLPClassifier; "
        "print('✅ Todos os módulos e bibliotecas foram importados com sucesso!')"
    )
    run_command([venv_python, "-c", validation_script])

    print("\n" + "=" * 60)
    print("🎉 AMBIENTE CONFIGURADO COM SUCESSO!")
    print("=" * 60)
    print("\n📌 Como executar o projeto usando o ambiente virtual:")
    if os.name == 'nt':
        print("  1. Ativar o venv no terminal:")
        print("     .venv\\Scripts\\activate")
        print("\n  2. Ou executar diretamente com o Python do venv:")
        print("     .venv\\Scripts\\python.exe src\\test_suite.py")
        print("     .venv\\Scripts\\python.exe src\\main.py")
    else:
        print("  1. Ativar o venv no terminal:")
        print("     source .venv/bin/activate")
        print("\n  2. Ou executar diretamente com o Python do venv:")
        print("     .venv/bin/python src/test_suite.py")
        print("     .venv/bin/python src/main.py")
    print("=" * 60)

if __name__ == "__main__":
    main()
