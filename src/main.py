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

<<<<<<< HEAD
from constant import PORCENTAGEM_ANALISADA
=======
from constant import PORCENTAGEM_ANALISADA, FINGERPRINT_BITS
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
from news_normalizer import NewsNormalizer
from fingerprintgenerator import FingerprintGenerator
from embedding_generator import EmbeddingGenerator
from mlp_model import NewsMLPClassifier

def normalize_sample_frac(frac: float) -> float:
    """Garante que a fração esteja entre 0.0 e 1.0, convertendo percentuais inteiros como 10 -> 0.1."""
    if frac is None:
        return 1.0
    if frac > 1.0:
        frac = frac / 100.0
    return max(0.0, min(1.0, float(frac)))

def load_fake_br_corpus(data_dir: str, sample_frac: float = PORCENTAGEM_ANALISADA, random_state: int = 42):
    """
    Carrega notícias do dataset Fake.br-Corpus (pastas data/fake e data/true contendo arquivos .txt).
    Mapeamento de classes: 1 = Fake News, 0 = Verdadeira / Real.
    Aplica amostragem estratificada/balanceada de acordo com a fração especificada.
    """
    fake_dir = os.path.join(data_dir, "fake")
    true_dir = os.path.join(data_dir, "true")

    if not os.path.isdir(fake_dir) or not os.path.isdir(true_dir):
        return [], np.array([])

    print(f"📂 Carregando dataset Fake.br-Corpus a partir de: {data_dir}")
    frac = normalize_sample_frac(sample_frac)

    def extract_id(filename):
        base = os.path.splitext(filename)[0]
        return int(base) if base.isdigit() else base

    fake_files = sorted([f for f in os.listdir(fake_dir) if f.endswith(".txt")], key=extract_id)
    true_files = sorted([f for f in os.listdir(true_dir) if f.endswith(".txt")], key=extract_id)

    fake_texts = []
    for f in fake_files:
        path = os.path.join(fake_dir, f)
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as file:
                content = file.read().strip()
                if content:
                    fake_texts.append(content)
        except Exception as e:
            print(f"⚠️ Erro ao ler {path}: {e}")

    true_texts = []
    for f in true_files:
        path = os.path.join(true_dir, f)
        try:
            with open(path, "r", encoding="utf-8-sig", errors="replace") as file:
                content = file.read().strip()
                if content:
                    true_texts.append(content)
        except Exception as e:
            print(f"⚠️ Erro ao ler {path}: {e}")

    total_fake = len(fake_texts)
    total_true = len(true_texts)
    total_all = total_fake + total_true
    print(f"📄 Arquivos válidos encontrados: {total_fake} fake e {total_true} true (total: {total_all})")

    rng = np.random.RandomState(random_state)
    # Amostragem determinística e balanceada (estratificada)
    if frac < 1.0:
        k_fake = max(1, int(round(total_fake * frac)))
        k_true = max(1, int(round(total_true * frac)))

        idx_fake = rng.choice(total_fake, size=k_fake, replace=False)
        idx_fake.sort()
        fake_texts = [fake_texts[i] for i in idx_fake]

        idx_true = rng.choice(total_true, size=k_true, replace=False)
        idx_true.sort()
        true_texts = [true_texts[i] for i in idx_true]

    combined_texts = fake_texts + true_texts
    combined_labels = np.array([1] * len(fake_texts) + [0] * len(true_texts), dtype=int)

    # Embaralhar mantendo correspondência texto-label
    shuffle_idx = np.arange(len(combined_texts))
    rng.shuffle(shuffle_idx)
    texts = [combined_texts[i] for i in shuffle_idx]
    labels = combined_labels[shuffle_idx]

    pct_display = frac * 100
    print(f"📊 Amostrado: {len(texts)} de {total_all} notícias válidas ({pct_display:.1f}% da base, {len(fake_texts)} Fake / {len(true_texts)} Real)")
    return texts, labels

def load_central_dos_fatos(csv_path: str, sample_frac: float = PORCENTAGEM_ANALISADA, max_rows: int = None, random_state: int = 42):
    """
    Carrega notícias do dataset Central dos Fatos (CSV delimitado por ponto e vírgula).
    Mapeia ratings para 1 (Fake / Boato / Enganoso) ou 0 (Verdadeiro / Comprovado).
    Aplica amostragem exata de acordo com a fração especificada.
    """
    if not os.path.exists(csv_path):
        return [], np.array([])
        
    print(f"📂 Carregando dataset Central dos Fatos: {csv_path}")
    frac = normalize_sample_frac(sample_frac)
    
    records = []
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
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
                
            records.append((combined, label))
    
    total_valid = len(records)
    
    # Amostragem determinística e exata
    if frac < 1.0 and total_valid > 0:
        np.random.seed(random_state)
        sample_size = max(1, int(round(total_valid * frac)))
        indices = np.random.choice(total_valid, size=sample_size, replace=False)
        indices.sort()
        records = [records[i] for i in indices]
        
    if max_rows and len(records) > max_rows:
        records = records[:max_rows]
        
    texts = [r[0] for r in records]
    labels = np.array([r[1] for r in records])
    
    pct_display = frac * 100
    print(f"📊 Amostrado: {len(texts)} de {total_valid} notícias válidas ({pct_display:.1f}% da base)")
    return texts, labels

def load_true_fake_csvs(true_path: str = "True.csv", fake_path: str = "Fake.csv", sample_frac: float = PORCENTAGEM_ANALISADA, random_state: int = 42):
    """
    Carrega notícias de arquivos True.csv e Fake.csv separados sem depender de pandas.
    """
    texts = []
    labels = []
    frac = normalize_sample_frac(sample_frac)
    
    for path, label in [(true_path, 0), (fake_path, 1)]:
        if os.path.exists(path):
            try:
                valid_items = []
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        title = row.get('title', '').strip()
                        text = row.get('text', '').strip()
                        combined = f"{title} {text}".strip()
                        if combined:
                            valid_items.append(combined)
                            
                total_valid = len(valid_items)
                if frac < 1.0 and total_valid > 0:
                    np.random.seed(random_state)
                    sample_size = max(1, int(round(total_valid * frac)))
                    indices = np.random.choice(total_valid, size=sample_size, replace=False)
                    indices.sort()
                    valid_items = [valid_items[i] for i in indices]
                    
                for item in valid_items:
                    texts.append(item)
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

    # Prioridade 1: Dataset Fake.br-Corpus (data/fake e data/true)
    fake_br_candidates = [
        os.path.join(project_root, "data"),
        os.path.join("data"),
        os.path.join("..", "data"),
        "."
    ]

    loaded = False
    texts, labels = [], np.array([])
    for candidate in fake_br_candidates:
        if os.path.isdir(os.path.join(candidate, "fake")) and os.path.isdir(os.path.join(candidate, "true")):
            texts, labels = load_fake_br_corpus(candidate, PORCENTAGEM_ANALISADA)
            loaded = True
            break

    # Prioridade 2: Dataset Central dos Fatos (CSV)
    if not loaded:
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
            loaded = True

    # Prioridade 3: True.csv / Fake.csv legados
    if not loaded:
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
<<<<<<< HEAD
    simhash_bits = 64
=======
    simhash_bits = FINGERPRINT_BITS
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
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

