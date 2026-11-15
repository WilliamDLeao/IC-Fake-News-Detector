import os
import numpy as np

from dataset_handler import DatasetHandler
from mlp_model import NewsMLPClassifier
from shortcut_audit import ShortcutAuditor


class OODEvaluator:
    """
    Avaliação Out-of-Domain (OOD) rigorosa.

    Além da acurácia global no corpus externo (Central dos Fatos), reporta:
    - MLP híbrida vs. baseline TF-IDF;
    - subconjunto com comprimento pareado, removendo o confundidor de tamanho;
    - tamanho efetivo de cada avaliação e o caminho do dataset utilizado.

    Diferente do treino, aqui NÃO há reajuste de vocabulário/embeddings: o normalizador,
    o gerador de fingerprints e o embedding já ajustados no treino são apenas aplicados.
    """

    def __init__(self, normalizer, fingerprint_generator, embedding_generator, fingerprint_bits: int):
        self.normalizer = normalizer
        self.fp_gen = fingerprint_generator
        self.emb_gen = embedding_generator
        self.fingerprint_bits = fingerprint_bits

    def build_features(self, texts):
        normalized = [self.normalizer.normalize_news(t) for t in texts]
        simhash = self.fp_gen.generate_simhash_matrix(normalized, bits=self.fingerprint_bits)
        embeddings = self.emb_gen.transform(normalized)
        return NewsMLPClassifier.concatenate_features(simhash, embeddings), normalized

    def evaluate(
        self,
        dataset_path: str,
        mlp,
        baseline,
        max_samples: int = 1500,
        balance_classes: bool = True,
        length_matched: bool = True,
        strict_labels: bool = True,
        random_state: int = 42,
    ):
        if not dataset_path or not os.path.exists(dataset_path):
            print(f"⚠️ Dataset OOD não encontrado: {dataset_path}")
            return None

        texts, labels = DatasetHandler.load_out_of_domain_dataset(
            dataset_path,
            max_samples=max_samples,
            balance_classes=balance_classes,
            strict_labels=strict_labels,
            random_state=random_state,
        )
        if len(texts) == 0 or len(np.unique(labels)) < 2:
            print("⚠️ Dataset OOD vazio ou com apenas uma classe após o mapeamento de rótulos.")
            return None

        X_ood, norm_ood = self.build_features(texts)

        result = {
            "dataset_path": os.path.abspath(dataset_path),
            "n": int(len(texts)),
            "n_fake": int(np.sum(labels == 1)),
            "n_real": int(np.sum(labels == 0)),
            "mlp": mlp.compute_detailed_metrics(X_ood, labels),
            "baseline": baseline.evaluate(norm_ood, labels),
            "length_matched": None,
        }

        if length_matched:
            lengths = np.array([len(t) for t in texts], dtype=float)
            matched_idx = ShortcutAuditor.length_matched_indices(
                lengths, labels, n_bins=5, random_state=random_state
            )
            if len(matched_idx) >= 40 and len(np.unique(labels[matched_idx])) == 2:
                matched_norm = [norm_ood[i] for i in matched_idx]
                result["length_matched"] = {
                    "n": int(len(matched_idx)),
                    "mlp": mlp.compute_detailed_metrics(X_ood[matched_idx], labels[matched_idx]),
                    "baseline": baseline.evaluate(matched_norm, labels[matched_idx]),
                }

        return result

    @staticmethod
    def format_report(result: dict) -> str:
        if not result:
            return "Avaliação OOD não executada."

        mlp_auc = result["mlp"].get("roc_auc")
        baseline_auc = result["baseline"].get("roc_auc")
        mlp_line = (
            f"     MLP híbrida:            Acurácia {result['mlp']['accuracy'] * 100:.2f}% | "
            f"F1 {result['mlp']['f1_score_weighted']:.4f}"
        )
        if mlp_auc is not None:
            mlp_line += f" | ROC-AUC {mlp_auc:.4f}"
        baseline_line = (
            f"     Baseline TF-IDF:        Acurácia {result['baseline']['accuracy'] * 100:.2f}% | "
            f"F1 {result['baseline']['f1_score_weighted']:.4f}"
        )
        if baseline_auc is not None:
            baseline_line += f" | ROC-AUC {baseline_auc:.4f}"

        lines = [
            "=" * 75,
            "🌐 RELATÓRIO OUT-OF-DOMAIN (OOD)",
            "=" * 75,
            f"   Dataset:                  {result['dataset_path']}",
            f"   Amostras (Fake / Real):   {result['n']} ({result['n_fake']} / {result['n_real']})",
            "",
            "   Global no domínio externo:",
            mlp_line,
            baseline_line,
        ]

        lm = result.get("length_matched")
        if lm:
            lines += [
                "",
                f"   Comprimento pareado ({lm['n']} amostras):",
                f"     MLP híbrida:            Acurácia {lm['mlp']['accuracy'] * 100:.2f}% | "
                f"F1 {lm['mlp']['f1_score_weighted']:.4f}",
                f"     Baseline TF-IDF:        Acurácia {lm['baseline']['accuracy'] * 100:.2f}% | "
                f"F1 {lm['baseline']['f1_score_weighted']:.4f}",
            ]
        else:
            lines.append("\n   ⚠️ Subconjunto com comprimento pareado indisponível (amostras insuficientes).")

        lines.append(
            "\n   ℹ️ Em OOD não há reajuste de vocabulário: a queda mede transferência real "
            "de domínio, não memorização do Fake.br."
        )
        return "\n".join(lines)

    @staticmethod
    def save_report(result: dict, output_path: str):
        if not result:
            return
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(OODEvaluator.format_report(result) + "\n")
