import sys
import subprocess

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

def run_command(command):
    print(f"⚙️ Executando: {' '.join(command)}")
    result = subprocess.run(command, capture_output=False)
    if result.returncode != 0:
        print(f"❌ Erro ao executar: {' '.join(command)}")
        sys.exit(result.returncode)

def main():
    print("=" * 60)
    print("📦 INSTALAÇÃO AUTOMÁTICA DE DEPENDÊNCIAS - FAKE NEWS DETECTOR")
    print("=" * 60)

    # 1. Atualizar pip
    print("\n[1/3] Atualizando o gerenciador pip...")
    run_command([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])

    # 2. Instalar dependências obrigatórias
    print("\n[2/3] Instalando dependências de requirements.txt...")
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    # 3. Teste rápido de importação
    print("\n[3/3] Validando ambiente e módulos instalados...")
    try:
        import numpy as np
        import scipy
        import sklearn
        from news_normalizer import NewsNormalizer
        from fingerprintgenerator import FingerprintGenerator
        from embedding_generator import EmbeddingGenerator
        from mlp_model import NewsMLPClassifier
        print("✅ Todos os módulos e bibliotecas foram importados com sucesso!")
    except Exception as e:
        print(f"❌ Falha na validação dos módulos: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("🎉 INSTALAÇÃO CONCLUÍDA COM SUCESSO!")
    print("👉 Para rodar a bateria de testes: python test_suite.py")
    print("👉 Para executar o detector:       python main.py")
    print("=" * 60)

if __name__ == "__main__":
    main()
