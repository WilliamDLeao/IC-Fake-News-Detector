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

class TestFakeNewsDetectorPipeline(unittest.TestCase):

    def setUp(self):
        self.normalizer = NewsNormalizer()
<<<<<<< HEAD
        self.fp_gen = FingerprintGenerator(hash_sizes=[64, 128])
=======
        self.fp_gen = FingerprintGenerator(hash_sizes=[64, 128, 512])
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
        self.emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=32)
        self.mlp = NewsMLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=42)

    def test_01_news_normalizer(self):
        """Testa regras de normalização para o idioma português e Central dos Fatos"""
        text = "BRASÍLIA (Folhapress) - O presidente Jair Bolsonaro autorizou R$ 50.000,00 no dia 15/05/2021 pela OMS. #boato (veja aqui)"
        norm_true = self.normalizer.normalize_news(text, is_true_news=True)
        norm_fake = self.normalizer.normalize_news(text, is_true_news=False)

        # Prefixo de agência deve ser removido apenas para true news
        self.assertNotIn("folhapress", norm_true)
        # Entidades substituídas
        self.assertIn("nome_pessoa", norm_true)
        self.assertIn("valor_monetario", norm_true)
        self.assertIn("data", norm_true)
        self.assertIn("organizacao", norm_true)
        # Boilerplate e tags de checagem removidos
        self.assertNotIn("(veja aqui)", norm_true)
        self.assertNotIn("#boato", norm_true)

    def test_02_simhash_vector_generation(self):
<<<<<<< HEAD
        """Testa geração do vetor binário SimHash"""
        text = "governo federal anuncia novas medidas para a saúde pública"
=======
        """Testa geração do vetor binário SimHash de 512 bits e outras dimensões"""
        text = "governo federal anuncia novas medidas para a saúde pública"
        vec_default = self.fp_gen.generate_simhash_vector(text)
        vec512 = self.fp_gen.generate_simhash_vector(text, bits=512)
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
        vec64 = self.fp_gen.generate_simhash_vector(text, bits=64)
        vec128 = self.fp_gen.generate_simhash_vector(text, bits=128)

        # Checar dimensões
<<<<<<< HEAD
=======
        self.assertEqual(vec_default.shape, (512,))
        self.assertEqual(vec512.shape, (512,))
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
        self.assertEqual(vec64.shape, (64,))
        self.assertEqual(vec128.shape, (128,))

        # Checar se contém apenas 0.0 e 1.0
<<<<<<< HEAD
        unique_vals = set(np.unique(vec64))
=======
        unique_vals = set(np.unique(vec512))
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
        self.assertTrue(unique_vals.issubset({0.0, 1.0}))

        # Matriz
        texts = [text, "outra notícia de teste sobre economia"]
<<<<<<< HEAD
        matrix = self.fp_gen.generate_simhash_matrix(texts, bits=64)
        self.assertEqual(matrix.shape, (2, 64))
=======
        matrix512 = self.fp_gen.generate_simhash_matrix(texts, bits=512)
        self.assertEqual(matrix512.shape, (2, 512))
        matrix_default = self.fp_gen.generate_simhash_matrix(texts)
        self.assertEqual(matrix_default.shape, (2, 512))
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)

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

        # Verificar dimensões (n_samples, embedding_dim)
        self.assertEqual(train_emb.shape[0], len(train_texts))
        self.assertEqual(test_emb.shape[0], len(test_texts))
        self.assertEqual(train_emb.shape[1], test_emb.shape[1])

    def test_04_feature_concatenation(self):
<<<<<<< HEAD
        """Testa a concatenação das assinaturas SimHash + Embedding"""
        simhash_feats = np.random.choice([0.0, 1.0], size=(10, 64))
=======
        """Testa a concatenação das assinaturas SimHash (512 bits) + Embedding (128 dims)"""
        simhash_feats = np.random.choice([0.0, 1.0], size=(10, 512))
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
        embedding_feats = np.random.randn(10, 128)

        combined = NewsMLPClassifier.concatenate_features(simhash_feats, embedding_feats)

<<<<<<< HEAD
        self.assertEqual(combined.shape, (10, 64 + 128))
        # Validar integridade dos blocos concatenados
        np.testing.assert_array_equal(combined[:, :64], simhash_feats)
        np.testing.assert_array_equal(combined[:, 64:], embedding_feats)
=======
        self.assertEqual(combined.shape, (10, 512 + 128))
        # Validar integridade dos blocos concatenados
        np.testing.assert_array_equal(combined[:, :512], simhash_feats)
        np.testing.assert_array_equal(combined[:, 512:], embedding_feats)
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)

    def test_05_mlp_training_and_prediction(self):
        """Testa o ciclo completo de treinamento, predição e probabilidades da MLP"""
        # Criar dados sintéticos reproduzíveis
        np.random.seed(42)
        X_sim = np.random.choice([0.0, 1.0], size=(40, 64))
        X_emb = np.random.randn(40, 32)
        X_all = NewsMLPClassifier.concatenate_features(X_sim, X_emb)
        y = np.array([0] * 20 + [1] * 20)

        # Treinar e avaliar
        results = self.mlp.train_and_evaluate(X_all, y, test_size=0.25)
        self.assertIn('accuracy', results)
        self.assertIn('f1_score', results)
        self.assertGreaterEqual(results['accuracy'], 0.0)
        self.assertLessEqual(results['accuracy'], 1.0)

        # Predições individuais
        preds = self.mlp.predict(X_all[:5])
        self.assertEqual(len(preds), 5)

        probs = self.mlp.predict_proba(X_all[:5])
        self.assertEqual(probs.shape, (5, 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), atol=1e-5)

    def test_06_load_fake_br_corpus(self):
        """Testa o carregador e balanceamento do dataset Fake.br-Corpus"""
        import os
        from main import load_fake_br_corpus
        data_candidates = ["data", "../data", os.path.join(os.path.dirname(__file__), "..", "data")]
        data_dir = next((d for d in data_candidates if os.path.isdir(os.path.join(d, "fake")) and os.path.isdir(os.path.join(d, "true"))), None)
        if data_dir:
            # Amostra pequena para teste rápido (1% da base -> 72 notícias balanceadas)
            texts, labels = load_fake_br_corpus(data_dir, sample_frac=0.01)
            self.assertGreater(len(texts), 0)
            self.assertEqual(len(texts), len(labels))
            self.assertEqual(np.sum(labels == 1), np.sum(labels == 0))
            self.assertTrue(all(isinstance(t, str) and len(t) > 0 for t in texts))

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 EXECUTANDO BATERIA DE TESTES RÁPIDOS")
    print("=" * 60)
    unittest.main(verbosity=2)
