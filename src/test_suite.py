import sys
import unittest
import numpy as np

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from news_normalizer import NewsNormalizer
from fingerprintgenerator import FingerprintGenerator
from embedding_generator import EmbeddingGenerator
from mlp_model import NewsMLPClassifier
from baseline_model import BaselineModel
from dataset_handler import DatasetHandler

class TestFakeNewsDetectorPipeline(unittest.TestCase):

    def setUp(self):
        self.normalizer = NewsNormalizer()
        self.fp_gen = FingerprintGenerator(hash_sizes=[64, 128, 512])
        self.emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=32)
        self.mlp = NewsMLPClassifier(hidden_layer_sizes=(32, 16), max_iter=50, random_state=42)

    def test_01_news_normalizer_label_blind(self):
        """Testa regras de normalização simétricas e livres de vazamento de veículos/fontes"""
        text = "BRASÍLIA (Folhapress) - G1 informa que o presidente autorizou R$ 50.000,00 no dia 15/05/2021 pela OMS. #boato (veja aqui) (Foto: Reuters)"
        # Higienização deve remover menções a agências e veículos independente do rótulo
        norm = self.normalizer.normalize_news(text)

        self.assertNotIn("folhapress", norm)
        self.assertNotIn("g1", norm)
        self.assertNotIn("reuters", norm)
        self.assertIn("valor_monetario", norm)
        self.assertIn("data", norm)
        self.assertNotIn("(veja aqui)", norm)
        self.assertNotIn("#boato", norm)

    def test_02_simhash_vector_generation(self):
        """Testa geração do vetor binário SimHash de 512 bits e outras dimensões"""
        text = "governo federal anuncia novas medidas para a saúde pública"
        vec512 = self.fp_gen.generate_simhash_vector(text, bits=512)
        vec64 = self.fp_gen.generate_simhash_vector(text, bits=64)

        self.assertEqual(vec512.shape, (512,))
        self.assertEqual(vec64.shape, (64,))

        # Checar se contém apenas 0.0 e 1.0
        unique_vals = set(np.unique(vec512))
        self.assertTrue(unique_vals.issubset({0.0, 1.0}))

        # Teste de distância de Hamming
        h1 = self.fp_gen.generate_simhash(text, bits=512)
        h2 = self.fp_gen.generate_simhash(text, bits=512)
        self.assertEqual(self.fp_gen.hamming_distance(h1, h2), 0)

    def test_03_embedding_generation(self):
        """Testa geração de embeddings e consistência de transform"""
        train_texts = [
            "o ministério da saúde iniciou campanha de vacinação contra a gripe",
            "vacinas causam efeitos colaterais graves segundo mensagem falsa",
            "economia brasileira tem crescimento no último trimestre",
            "alta da inflação impacta o preço dos combustíveis e alimentos"
        ]
        test_texts = ["nova campanha de vacinação contra doenças"]

        train_emb = self.emb_gen.fit_transform(train_texts)
        test_emb = self.emb_gen.transform(test_texts)

        self.assertEqual(train_emb.shape[0], len(train_texts))
        self.assertEqual(test_emb.shape[0], len(test_texts))
        self.assertEqual(train_emb.shape[1], test_emb.shape[1])

    def test_04_feature_concatenation(self):
        """Testa a concatenação das assinaturas SimHash (512 bits) + Embedding (128 dims)"""
        simhash_feats = np.random.choice([0.0, 1.0], size=(10, 512))
        embedding_feats = np.random.randn(10, 128)

        combined = NewsMLPClassifier.concatenate_features(simhash_feats, embedding_feats)
        self.assertEqual(combined.shape, (10, 512 + 128))
        np.testing.assert_array_equal(combined[:, :512], simhash_feats)
        np.testing.assert_array_equal(combined[:, 512:], embedding_feats)

    def test_05_mlp_training_val_loss_and_early_stopping(self):
        """Testa o ciclo de treinamento da MLP monitorando train_loss e val_loss"""
        np.random.seed(42)
        X = np.random.randn(60, 32)
        y = np.array([0] * 30 + [1] * 30)

        self.mlp.fit(X, y, verbose=False)
        hist = self.mlp.training_history

        self.assertIn('train_loss_curve', hist)
        self.assertIn('val_loss_curve', hist)
        self.assertGreater(len(hist['train_loss_curve']), 0)
        self.assertGreater(len(hist['val_loss_curve']), 0)
        self.assertGreaterEqual(hist['best_epoch'], 1)

        # Predições
        preds = self.mlp.predict(X[:5])
        self.assertEqual(len(preds), 5)
        probs = self.mlp.predict_proba(X[:5])
        self.assertEqual(probs.shape, (5, 2))

    def test_06_confidence_intervals(self):
        """Testa o cálculo do intervalo de confiança de 95% para acurácia"""
        y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0] * 10)
        y_pred = y_true.copy()
        # Injetar alguns erros
        y_pred[0] = 0
        y_pred[1] = 1

        ci = NewsMLPClassifier.compute_confidence_intervals(y_true, y_pred, n_bootstraps=100)
        self.assertIn('accuracy', ci)
        self.assertIn('margin_error', ci)
        self.assertIn('bootstrap_ci95_accuracy', ci)
        self.assertLess(ci['bootstrap_ci95_accuracy'][0], ci['accuracy'] + 0.01)
        self.assertGreater(ci['bootstrap_ci95_accuracy'][1], ci['accuracy'] - 0.01)

    def test_07_baseline_model(self):
        """Testa o modelo Baseline (TF-IDF + Regressão Logística)"""
        train_texts = [
            "notícia verdadeira sobre investimentos na educação",
            "governo aprova orçamento para novas escolas públicas",
            "boato falso afirma que vacina implanta chip rastreador",
            "mensagem enganosa mente sobre conspiração internacional"
        ]
        train_y = np.array([0, 0, 1, 1])

        test_texts = [
            "investimento em educação e escolas",
            "conspiração falsa e vacina mentirosa"
        ]
        test_y = np.array([0, 1])

        baseline = BaselineModel(model_type="logistic_regression")
        baseline.fit(train_texts, train_y)
        res = baseline.evaluate(test_texts, test_y)

        self.assertIn('accuracy', res)
        self.assertIn('f1_score_weighted', res)
        self.assertIn('accuracy_margin_error', res)

    def test_08_dataset_deduplication_and_grouping(self):
        """Testa deduplicação e prevenção de vazamento de grupos"""
        samples = [
            {'text': 'notícia duplicada teste', 'label': 1, 'pair_id': 1},
            {'text': 'notícia duplicada teste', 'label': 1, 'pair_id': 2},  # Duplicata exata
            {'text': 'notícia sobre economia e finanças', 'label': 0, 'pair_id': 1},
            {'text': 'notícia sobre saúde e ciência', 'label': 0, 'pair_id': 3},
            {'text': 'notícia falsa sobre remédio milagroso', 'label': 1, 'pair_id': 3},
        ]
        norm_texts = [s['text'] for s in samples]
        filtered_s, filtered_n, _, group_ids = DatasetHandler.deduplicate_and_group(samples, norm_texts)

        # A duplicata exata de mesma classe deve ser removida
        self.assertEqual(len(filtered_s), 4)
        self.assertEqual(len(group_ids), 4)

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 EXECUTANDO BATERIA DE TESTES DO PIPELINE")
    print("=" * 60)
    unittest.main(verbosity=2)
