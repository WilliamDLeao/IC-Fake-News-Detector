import os
import sys
import time
import numpy as np

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from constant import PORCENTAGEM_ANALISADA, FINGERPRINT_BITS, TAU_HAMMING_THRESHOLD
from dataset_handler import DatasetHandler
from news_normalizer import NewsNormalizer
from fingerprintgenerator import FingerprintGenerator
from embedding_generator import EmbeddingGenerator
from baseline_model import BaselineModel
from mlp_model import NewsMLPClassifier

def main():
    print("=" * 75)
    print("🚀 PIPELINE HÍBRIDO AVANÇADO: SIMHASH + EMBEDDING + MLP COM PREVENÇÃO DE VAZAMENTO")
    print("=" * 75)
    start_time = time.time()

    src_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(src_dir, ".."))
    plots_dir = os.path.join(project_root, "outputs", "plots")

    # ---------------------------------------------------------
    # 1. Carregamento dos dados do Fake.br-Corpus (In-Domain)
    # ---------------------------------------------------------
    fake_br_candidates = [
        os.path.join(project_root, "data"),
        os.path.join("data"),
        os.path.join("..", "data"),
        "."
    ]

    data_dir = None
    for candidate in fake_br_candidates:
        if os.path.isdir(os.path.join(candidate, "fake")) and os.path.isdir(os.path.join(candidate, "true")):
            data_dir = candidate
            break

    if not data_dir:
        print("❌ Dataset Fake.br-Corpus não encontrado nas pastas data/fake e data/true!")
        return

    samples = DatasetHandler.load_fake_br_corpus(data_dir, sample_frac=PORCENTAGEM_ANALISADA)
    if len(samples) == 0:
        print("❌ Nenhuma notícia válida carregada!")
        return

    # ---------------------------------------------------------
    # 2. Normalização Rigorosa e Cega à Classe (Prevenção de Viés de Fonte)
    # ---------------------------------------------------------
    print("\n🔄 [1/6] Normalizando textos com NewsNormalizer (label-blind / sem artefatos de veículos)...")
    normalizer = NewsNormalizer()
    raw_texts = [s['text'] for s in samples]
    normalized_texts = [normalizer.normalize_news(t) for t in raw_texts]
    print(f"✅ {len(normalized_texts)} textos normalizados.")

    # ---------------------------------------------------------
    # 3. Geração das Assinaturas SimHash
    # ---------------------------------------------------------
    print(f"\n🔑 [2/6] Gerando fingerprints SimHash ({FINGERPRINT_BITS} bits)...")
    fp_gen = FingerprintGenerator(hash_sizes=[FINGERPRINT_BITS])
    simhash_features = fp_gen.generate_simhash_matrix(normalized_texts, bits=FINGERPRINT_BITS)
    print(f"✅ Matriz SimHash: {simhash_features.shape}")

    # ---------------------------------------------------------
    # 4. Deduplicação por Similaridade e Agrupamento Sem Vazamento (Zero Leakage)
    # ---------------------------------------------------------
    print("\n🧹 [3/6] Deduplicação e Agrupamento por Similaridade (Near-Duplicates & Pares Alinhados)...")
    filtered_samples, filtered_norm_texts, filtered_simhash, group_ids = DatasetHandler.deduplicate_and_group(
        samples, normalized_texts, simhash_features, tau_hamming=TAU_HAMMING_THRESHOLD
    )

    # Divisão Estratificada por Grupos (StratifiedGroupKFold)
    train_idx, test_idx = DatasetHandler.split_stratified_group(filtered_samples, group_ids, test_size=0.2, random_state=42)

    # Separação dos subconjuntos de Treino e Teste
    norm_train = [filtered_norm_texts[i] for i in train_idx]
    norm_test = [filtered_norm_texts[i] for i in test_idx]
    y_train = np.array([filtered_samples[i]['label'] for i in train_idx], dtype=int)
    y_test = np.array([filtered_samples[i]['label'] for i in test_idx], dtype=int)

    simhash_train = filtered_simhash[train_idx]
    simhash_test = filtered_simhash[test_idx]

    # ---------------------------------------------------------
    # 5. Geração de Embeddings (Ajuste estritamente no Treino para evitar vazamento)
    # ---------------------------------------------------------
    print("\n🧠 [4/6] Gerando Embeddings Semânticos densos (Ajuste estrito no conjunto de Treino)...")
    emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=128, binarize=False)
    emb_train = emb_gen.fit_transform(norm_train)
    emb_test = emb_gen.transform(norm_test)
    print(f"✅ Embeddings gerados: Treino {emb_train.shape} | Teste {emb_test.shape}")

    # Concatenação das assinaturas híbridas
    X_train = NewsMLPClassifier.concatenate_features(simhash_train, emb_train)
    X_test = NewsMLPClassifier.concatenate_features(simhash_test, emb_test)
    print(f"✅ Vetor de características híbrido combinado: Treino {X_train.shape} | Teste {X_test.shape}")

    # ---------------------------------------------------------
    # 6. Avaliação do Modelo Baseline (TF-IDF + Regressão Logística)
    # ---------------------------------------------------------
    print("\n🥊 [5/6] Treinando Modelo de Baseline Clássico (TF-IDF + Regressão Logística)...")
    baseline = BaselineModel(model_type="logistic_regression", random_state=42)
    baseline.fit(norm_train, y_train)
    baseline_metrics = baseline.evaluate(norm_test, y_test)
    print(f"✅ Baseline Treinado. Acurácia no Teste: {baseline_metrics['accuracy'] * 100:.2f}% ± {baseline_metrics['accuracy_margin_error'] * 100:.2f}% (F1-Score: {baseline_metrics['f1_score_weighted']:.4f})")

    fake_terms, real_terms = baseline.top_discriminative_features(n=12)
    if fake_terms:
        print("🔎 Auditoria de marcas de fonte (termos mais discriminativos):")
        print("   Fake: " + ", ".join(f"{t}({w:+.2f})" for t, w in fake_terms))
        print("   Real: " + ", ".join(f"{t}({w:+.2f})" for t, w in real_terms))

    # ---------------------------------------------------------
    # 7. Treinamento da MLP com Early Stopping e Monitoramento de Val Loss
    # ---------------------------------------------------------
    print("\n🧠 [6/6] Treinando Rede Neural MLP com Early Stopping monitorando Val Loss...")
    mlp = NewsMLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=150,
        random_state=42,
        early_stopping=True,
        patience=8,
        min_delta=1e-4,
        validation_fraction=0.15
    )

    mlp.fit(X_train, y_train)
    metrics = mlp.compute_detailed_metrics(X_test, y_test, X_train=X_train, y_train=y_train)

    # ---------------------------------------------------------
    # 8. Avaliação Fora do Domínio (Out-of-Domain - Central dos Fatos)
    # ---------------------------------------------------------
    central_candidates = [
        os.path.join(project_root, "data", "central_de_fatos.csv"),
        os.path.join("data", "central_de_fatos.csv"),
        os.path.join("..", "data", "central_de_fatos.csv"),
        "central_de_fatos.csv"
    ]
    central_path = None
    for cand in central_candidates:
        if os.path.exists(cand):
            central_path = cand
            break

    ood_metrics = None
    if central_path:
        print(f"\n🌐 Avaliando Generalização Fora do Domínio (OOD) com Central dos Fatos...")
        ood_texts, ood_labels = DatasetHandler.load_out_of_domain_dataset(central_path, max_samples=1500, random_state=42)
        if len(ood_texts) > 0 and len(np.unique(ood_labels)) > 1:
            ood_norm_texts = [normalizer.normalize_news(t) for t in ood_texts]
            ood_simhash = fp_gen.generate_simhash_matrix(ood_norm_texts, bits=FINGERPRINT_BITS)
            ood_emb = emb_gen.transform(ood_norm_texts)
            X_ood = NewsMLPClassifier.concatenate_features(ood_simhash, ood_emb)

            ood_metrics = mlp.compute_detailed_metrics(X_ood, ood_labels)
            print(f"✅ Avaliação OOD concluída. Acurácia OOD: {ood_metrics['accuracy'] * 100:.2f}% (F1-Score: {ood_metrics['f1_score_weighted']:.4f})")

    # ---------------------------------------------------------
    # 9. Exibição do Dashboard e Salvamento de Gráficos
    # ---------------------------------------------------------
    mlp.print_metrics_dashboard(metrics, baseline_metrics=baseline_metrics, ood_metrics=ood_metrics)

    y_proba = None
    try:
        y_proba = mlp.predict_proba(X_test)
    except Exception:
        pass

    mlp.save_learning_plots(
        metrics,
        output_dir=plots_dir,
        y_test=y_test,
        y_proba=y_proba,
        baseline_metrics=baseline_metrics,
        ood_metrics=ood_metrics
    )

    total_time = time.time() - start_time
    print(f"\n⏱️ Tempo total de execução: {total_time:.2f} segundos")
    print(f"📊 Gráficos atualizados disponíveis em: {os.path.abspath(plots_dir)}")
    print("🎉 Pipeline finalizado com êxito!")

if __name__ == "__main__":
    main()
