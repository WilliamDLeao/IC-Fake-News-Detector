import os
import sys
import time
import numpy as np

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from constant import (
    PORCENTAGEM_ANALISADA,
    FINGERPRINT_BITS,
    TAU_HAMMING_THRESHOLD,
    NORMALIZACAO_AGRESSIVA,
    EXECUTAR_AUDITORIA_ATALHOS,
    LIMIAR_ATALHO,
    AVALIACAO_COMPRIMENTO_PARCEADO,
    EXECUTAR_AVALIACAO_OOD,
    MAX_AMOSTRAS_OOD,
    OOD_ROTULOS_ESTRITOS,
    INCLUIR_FAKERECOGNA,
    FAKERECOGNA_ARQUIVO,
    EQUILIBRAR_FONTES_POR_CLASSE,
    MAX_AMOSTRAS_FAKERECOGNA_POR_CLASSE,
)
from dataset_handler import DatasetHandler
from news_normalizer import NewsNormalizer
from fingerprintgenerator import FingerprintGenerator
from embedding_generator import EmbeddingGenerator
from baseline_model import BaselineModel
from mlp_model import NewsMLPClassifier
from shortcut_audit import ShortcutAuditor
from ood_evaluation import OODEvaluator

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
    # 1b. Carregamento do FakeRecogna (In-Domain adicional)
    # ---------------------------------------------------------
    if INCLUIR_FAKERECOGNA:
        recogna_candidates = [
            os.path.join(project_root, "data", FAKERECOGNA_ARQUIVO),
            os.path.join("data", FAKERECOGNA_ARQUIVO),
            os.path.join("..", "data", FAKERECOGNA_ARQUIVO),
            FAKERECOGNA_ARQUIVO,
        ]
        recogna_path = next((c for c in recogna_candidates if os.path.exists(c)), None)

        if not recogna_path:
            print(f"⚠️ FakeRecogna não encontrado ({FAKERECOGNA_ARQUIVO}); seguindo apenas com o Fake.br.")
        else:
            fake_br_fake = sum(1 for s in samples if s['label'] == 1)
            fake_br_real = sum(1 for s in samples if s['label'] == 0)

            max_per_class = MAX_AMOSTRAS_FAKERECOGNA_POR_CLASSE
            if EQUILIBRAR_FONTES_POR_CLASSE:
                source_cap = min(fake_br_fake, fake_br_real)
                max_per_class = source_cap if max_per_class is None else min(max_per_class, source_cap)
            if max_per_class is not None and max_per_class <= 0:
                max_per_class = None

            recogna_samples = DatasetHandler.load_fake_recogna_corpus(
                recogna_path, max_samples_per_class=max_per_class
            )
            samples.extend(recogna_samples)

    source_counts = {}
    for sample in samples:
        source = sample.get('source', 'fake.br')
        source_counts.setdefault(source, {'fake': 0, 'real': 0})
        source_counts[source]['fake' if sample['label'] == 1 else 'real'] += 1
    combined_summary = " | ".join(
        f"{source}: {counts['fake']} Fake / {counts['real']} Real"
        for source, counts in sorted(source_counts.items())
    )
    print(f"📚 Corpus combinado para treino: {len(samples)} notícias -> {combined_summary}")

    # ---------------------------------------------------------
    # 2. Normalização Rigorosa e Cega à Classe (Prevenção de Viés de Fonte)
    # ---------------------------------------------------------
    print("\n🔄 [1/6] Normalizando textos com NewsNormalizer (label-blind / sem artefatos de veículos)...")
    normalizer = NewsNormalizer(aggressive=NORMALIZACAO_AGRESSIVA)
    raw_texts = [s['text'] for s in samples]
    normalized_texts = [normalizer.normalize_news(t) for t in raw_texts]
    print(f"✅ {len(normalized_texts)} textos normalizados (modo agressivo: {NORMALIZACAO_AGRESSIVA}).")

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

    # Divisão Estratificada por Grupos (StratifiedGroupKFold), estratificada também por fonte
    source_ids = np.array([s.get('source', 'fake.br') for s in filtered_samples])
    train_idx, test_idx = DatasetHandler.split_stratified_group(
        filtered_samples, group_ids, test_size=0.2, random_state=42, source_ids=source_ids
    )

    # Separação dos subconjuntos de Treino e Teste
    norm_train = [filtered_norm_texts[i] for i in train_idx]
    norm_test = [filtered_norm_texts[i] for i in test_idx]
    y_train = np.array([filtered_samples[i]['label'] for i in train_idx], dtype=int)
    y_test = np.array([filtered_samples[i]['label'] for i in test_idx], dtype=int)

    simhash_train = filtered_simhash[train_idx]
    simhash_test = filtered_simhash[test_idx]

    # ---------------------------------------------------------
    # 4b. Auditoria de Atalhos (metadados/artefatos, sem conteúdo)
    # ---------------------------------------------------------
    y_filtered = np.array([s['label'] for s in filtered_samples], dtype=int)
    raw_filtered_texts = [s['text'] for s in filtered_samples]

    if EXECUTAR_AUDITORIA_ATALHOS:
        print("\n🕵️ [3b/6] Auditoria de atalhos (classificador só com metadados/artefatos)...")
        artifact_auditor = ShortcutAuditor(include_length=False, threshold=LIMIAR_ATALHO)
        metadata_auditor = ShortcutAuditor(include_length=True, threshold=LIMIAR_ATALHO)

        raw_artifact = artifact_auditor.audit(raw_filtered_texts, y_filtered, train_idx, test_idx)
        norm_artifact = artifact_auditor.audit(filtered_norm_texts, y_filtered, train_idx, test_idx)
        metadata_audit = metadata_auditor.audit(raw_filtered_texts, y_filtered, train_idx, test_idx)

        print(artifact_auditor.format_report(
            raw_artifact, title="ANTES da normalização (artefatos, sem comprimento)"
        ))
        print(artifact_auditor.format_report(
            norm_artifact, title="DEPOIS da normalização (artefatos, sem comprimento)"
        ))
        print(metadata_auditor.format_report(
            metadata_audit, title="VAZAMENTO DE COMPRIMENTO (metadados + tamanho)"
        ))
        print(
            "ℹ️  O comprimento não é removível por pré-processamento de texto; porque fake e real "
            "têm tamanhos muito distintos, use a avaliação com comprimento pareado abaixo para "
            "medir desempenho baseado em conteúdo."
        )

        try:
            report_path = os.path.join(project_root, "outputs", "shortcut_audit_report.txt")
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as fh:
                fh.write(artifact_auditor.format_report(
                    raw_artifact, title="ANTES da normalização (artefatos, sem comprimento)"
                ) + "\n\n")
                fh.write(artifact_auditor.format_report(
                    norm_artifact, title="DEPOIS da normalização (artefatos, sem comprimento)"
                ) + "\n\n")
                fh.write(metadata_auditor.format_report(
                    metadata_audit, title="VAZAMENTO DE COMPRIMENTO (metadados + tamanho)"
                ) + "\n")
            print(f"💾 Relatório de atalhos salvo em: {report_path}")
        except Exception as exc:
            print(f"⚠️ Não foi possível salvar o relatório de atalhos: {exc}")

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
    # 7b. Desempenho por fonte (detecta viés de origem/veículo)
    # ---------------------------------------------------------
    sources_test = np.array([filtered_samples[i].get('source', 'fake.br') for i in test_idx])
    print("\n🔬 [6b/6] Desempenho por fonte no teste (auditoria de viés de origem):")
    for source in sorted(set(sources_test.tolist())):
        source_mask = sources_test == source
        if int(source_mask.sum()) < 20 or len(np.unique(y_test[source_mask])) < 2:
            print(f"   - {source}: amostras insuficientes para avaliação isolada.")
            continue

        source_positions = np.where(source_mask)[0]
        source_metrics = mlp.compute_detailed_metrics(X_test[source_mask], y_test[source_mask])
        source_baseline = baseline.evaluate(
            [norm_test[i] for i in source_positions], y_test[source_mask]
        )
        print(
            f"   - {source}: n={int(source_mask.sum())} | "
            f"MLP acc {source_metrics['accuracy'] * 100:.2f}% (F1 {source_metrics['f1_score_weighted']:.4f}) | "
            f"Baseline acc {source_baseline['accuracy'] * 100:.2f}% (F1 {source_baseline['f1_score_weighted']:.4f})"
        )

        source_lengths = np.array(
            [len(filtered_samples[test_idx[pos]]['text']) for pos in source_positions], dtype=float
        )
        source_matched = ShortcutAuditor.length_matched_indices(
            source_lengths, y_test[source_mask], n_bins=5, random_state=42
        )
        if len(source_matched) >= 20 and len(np.unique(y_test[source_mask][source_matched])) == 2:
            matched_metrics = mlp.compute_detailed_metrics(
                X_test[source_mask][source_matched], y_test[source_mask][source_matched]
            )
            print(
                f"     ↳ comprimento pareado (n={len(source_matched)}): "
                f"MLP acc {matched_metrics['accuracy'] * 100:.2f}% "
                f"(F1 {matched_metrics['f1_score_weighted']:.4f})"
            )

    # ---------------------------------------------------------
    # 8. Avaliação Fora do Domínio (Out-of-Domain - Central dos Fatos)
    # ---------------------------------------------------------
    central_candidates = [
        os.path.join(project_root, "data", "central_de_fatos.csv"),
        os.path.join("data", "central_de_fatos.csv"),
        os.path.join("..", "data", "central_de_fatos.csv"),
        "central_de_fatos.csv"
    ]
    central_path = next((c for c in central_candidates if os.path.exists(c)), None)

    ood_metrics = None
    ood_result = None
    if EXECUTAR_AVALIACAO_OOD:
        if not central_path:
            print(
                "\n⚠️ Avaliação OOD não executada: coloque o arquivo em "
                "data/central_de_fatos.csv ou reative-o com: "
                "git checkout 3b7f3b5 -- data/central_de_fatos.csv"
            )
        else:
            print("\n🌐 Avaliando Generalização Fora do Domínio (OOD) — MLP e baseline...")
            ood_evaluator = OODEvaluator(
                normalizer=normalizer,
                fingerprint_generator=fp_gen,
                embedding_generator=emb_gen,
                fingerprint_bits=FINGERPRINT_BITS,
            )
            ood_result = ood_evaluator.evaluate(
                central_path,
                mlp,
                baseline,
                max_samples=MAX_AMOSTRAS_OOD,
                balance_classes=True,
                length_matched=True,
                strict_labels=OOD_ROTULOS_ESTRITOS,
                random_state=42,
            )
            if ood_result is not None:
                ood_metrics = ood_result["mlp"]
                print(OODEvaluator.format_report(ood_result))
                report_path = os.path.join(project_root, "outputs", "ood_report.txt")
                OODEvaluator.save_report(ood_result, report_path)
                print(f"💾 Relatório OOD salvo em: {report_path}")

    # ---------------------------------------------------------
    # 8b. Avaliação com Comprimento Pareado (remove o atalho de tamanho)
    # ---------------------------------------------------------
    length_matched_metrics = None
    length_matched_baseline = None
    if AVALIACAO_COMPRIMENTO_PARCEADO:
        lengths_test = np.array([len(filtered_samples[i]['text']) for i in test_idx], dtype=float)
        matched_local = ShortcutAuditor.length_matched_indices(
            lengths_test, y_test, n_bins=5, n_per_class_per_bin=None, random_state=42
        )

        if len(matched_local) >= 40 and len(np.unique(y_test[matched_local])) == 2:
            print("\n📏 Avaliação com comprimento pareado (fake/real com mesma faixa de tamanho)...")
            X_test_matched = X_test[matched_local]
            y_test_matched = y_test[matched_local]
            norm_test_matched = [norm_test[pos] for pos in matched_local]

            length_matched_metrics = mlp.compute_detailed_metrics(X_test_matched, y_test_matched)
            length_matched_baseline = baseline.evaluate(norm_test_matched, y_test_matched)

            print(
                f"   MLP híbrida:        Acurácia {length_matched_metrics['accuracy'] * 100:.2f}% "
                f"(F1 {length_matched_metrics['f1_score_weighted']:.4f}) em {len(y_test_matched)} amostras"
            )
            print(
                f"   Baseline TF-IDF:    Acurácia {length_matched_baseline['accuracy'] * 100:.2f}% "
                f"(F1 {length_matched_baseline['f1_score_weighted']:.4f})"
            )
            print(
                "   ℹ️ Esta é a estimativa mais honesta de desempenho por conteúdo: fake e real "
                "possuem distribuições de comprimento equivalentes neste subconjunto."
            )
        else:
            print("\n⚠️ Subconjunto de comprimento pareado insuficiente para avaliação.")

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
