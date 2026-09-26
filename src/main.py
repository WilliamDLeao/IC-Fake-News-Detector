import os
import sys
import csv
import time
import numpy as np

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from constant import PORCENTAGEM_ANALISADA
from news_normalizer import NewsNormalizer
from fingerprintgenerator import FingerprintGenerator
from embedding_generator import EmbeddingGenerator
from mlp_model import NewsMLPClassifier

def load_central_dos_fatos(csv_path: str, sample_frac: float = PORCENTAGEM_ANALISADA, max_rows: int = None):
    """
    Carrega notícias do dataset Central dos Fatos (CSV delimitado por ponto e vírgula).
    Mapeia ratings para 1 (Fake / Boato / Enganoso) ou 0 (Verdadeiro / Comprovado).
    """
    if not os.path.exists(csv_path):
        return [], np.array([])
        
    print(f"📂 Carregando dataset Central dos Fatos: {csv_path}")
    texts = []
    labels = []
    
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f, delimiter=';')
        for i, row in enumerate(reader):
            if max_rows and len(texts) >= max_rows:
                break
            if sample_frac < 1.0 and np.random.rand() > sample_frac:
                continue
                
            title = row.get('title', '').strip()
            text_content = row.get('text_news', '').strip()
            combined = f"{title} {text_content}".strip()
            
            if not combined:
                continue
                
            rating = str(row.get('rating', '')).lower()
            
            # Mapeamento de classes: 1 = Fake/Desinformação, 0 = Fato/Verdadeiro
            if any(term in rating for term in ['falso', 'boato', 'fake', 'enganoso', 'distorcido', 'fora de contexto']):
                label = 1
            elif any(term in rating for term in ['verdadeiro', 'comprovado', 'fato']):
                label = 0
            else:
                label = 1  # Maioria dos fact-checks são desmentidos de desinformação
                
            texts.append(combined)
            labels.append(label)
        
    return texts, np.array(labels)

def load_true_fake_csvs(true_path: str = "True.csv", fake_path: str = "Fake.csv", sample_frac: float = PORCENTAGEM_ANALISADA):
    """
    Carrega notícias de arquivos True.csv e Fake.csv separados sem depender de pandas.
    """
    texts = []
    labels = []
    
    for path, label in [(true_path, 0), (fake_path, 1)]:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                if sample_frac < 1.0:
                    np.random.seed(42)
                    sample_size = max(1, int(len(rows) * sample_frac))
                    indices = np.random.choice(len(rows), size=sample_size, replace=False)
                    rows = [rows[i] for i in indices]
                for row in rows:
                    title = row.get('title', '').strip()
                    text = row.get('text', '').strip()
                    combined = f"{title} {text}".strip()
                    if combined:
                        texts.append(combined)
                        labels.append(label)
            except Exception as e:
                print(f"⚠️ Erro ao ler {path}: {e}")
                
    return texts, np.array(labels)

def main():
    print("=" * 60)
    print("🚀 INICIANDO PIPELINE: SIMHASH + EMBEDDING + MLP")
    print("=" * 60)
    start_time = time.time()

    # 1. Carregamento dos dados
    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(src_dir, ".."))

    central_candidates = [
        os.path.join(project_root, "data", "central_de_fatos.csv"),
        os.path.join("data", "central_de_fatos.csv"),
        os.path.join("..", "data", "central_de_fatos.csv"),
        "central_de_fatos.csv"
    ]
    
    central_path = None
    for candidate in central_candidates:
        if os.path.exists(candidate):
            central_path = candidate
            break

    if central_path:
        texts, labels = load_central_dos_fatos(central_path, PORCENTAGEM_ANALISADA)
    else:
        texts, labels = load_true_fake_csvs("True.csv", "Fake.csv", PORCENTAGEM_ANALISADA)

    if len(texts) == 0:
        print("❌ Nenhuma notícia encontrada para processamento!")
        return

    print(f"📊 Total de notícias carregadas: {len(texts)} (Fakes: {np.sum(labels == 1)}, Reais: {np.sum(labels == 0)})")

    # 2. Normalização de Textos
    print("\n🔄 [1/4] Normalizando textos com NewsNormalizer...")
    normalizer = NewsNormalizer()
    normalized_texts = [normalizer.normalize_news(t, is_true_news=(l == 0)) for t, l in zip(texts, labels)]
    print(f"✅ {len(normalized_texts)} textos normalizados.")

    # 3. Geração da Assinatura Binária SimHash
    simhash_bits = 64
    print(f"\n🔑 [2/4] Gerando assinaturas binárias SimHash ({simhash_bits} bits)...")
    fp_gen = FingerprintGenerator(hash_sizes=[simhash_bits])
    simhash_features = fp_gen.generate_simhash_matrix(normalized_texts, bits=simhash_bits)
    print(f"✅ Matriz SimHash gerada: shape {simhash_features.shape}")

    # 4. Geração dos Embeddings
    embedding_dim = 128
    print(f"\n🧠 [3/4] Gerando assinaturas de Embedding ({embedding_dim} dimensões)...")
    emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=embedding_dim)
    embedding_features = emb_gen.fit_transform(normalized_texts)
    print(f"✅ Matriz de Embeddings gerada: shape {embedding_features.shape}")

    # 5. Concatenação das Assinaturas (SimHash + Embedding)
    print("\n🔗 [4/4] Concatenando assinatura SimHash + Embedding...")
    X_combined = NewsMLPClassifier.concatenate_features(simhash_features, embedding_features)
    y = np.array(labels)
    print(f"✅ Vetor de características combinado: shape {X_combined.shape} ({simhash_features.shape[1]} bits SimHash + {embedding_features.shape[1]} dims Embedding)")

    # 6. Treinamento e Avaliação da MLP com Gráficos de Aprendizado
    plots_dir = os.path.join(project_root, "outputs", "plots")
    
    mlp = NewsMLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42
    )
    
    # Se houver mais de uma classe e amostras suficientes
    if len(np.unique(y)) > 1 and len(y) >= 10:
        results = mlp.train_and_evaluate(X_combined, y, test_size=0.2, save_plots=True, plots_dir=plots_dir)
    else:
        print("⚠️ Poucas amostras ou apenas 1 classe para divisão treino/teste. Executando ajuste direto...")
        mlp.fit(X_combined, y)
        metrics = mlp.compute_detailed_metrics(X_combined, y, X_train=X_combined, y_train=y)
        mlp.print_metrics_dashboard(metrics, title="MÉTRICAS NO CONJUNTO COMPLETO")
        mlp.save_learning_plots(metrics, output_dir=plots_dir, y_test=y)

    total_time = time.time() - start_time
    print(f"\n⏱️ Tempo total de execução: {total_time:.2f} segundos")
    print(f"📊 Gráficos de aprendizado salvos em: {os.path.abspath(plots_dir)}")
    print("🎉 Pipeline finalizado com sucesso!")

if __name__ == "__main__":
    main()

