import csv
import os
import sys
import tempfile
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
from shortcut_audit import ShortcutAuditor, ShortcutFeatureExtractor
from ood_evaluation import OODEvaluator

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

    def test_09_aggressive_normalization_removes_artifacts(self):
        """Modo agressivo deve eliminar placeholders e boilerplates que viram atalho"""
        text = (
            "SÃO PAULO (Folhapress) - Leia também: matéria relacionada. "
            "Fonte: Reuters. Foto: Reprodução. Publicidade. "
            "O valor foi R$ 50.000,00 em 15/05/2021. https://exemplo.com @perfil #tag"
        )
        normalizer = NewsNormalizer(aggressive=True)
        norm = normalizer.normalize_news(text)

        for artifact in ["url", "data", "numero", "valor_monetario", "mencao", "hashtag",
                         "leia tambem", "fonte", "reuters", "reproducao", "publicidade"]:
            self.assertNotIn(artifact, norm)
        self.assertGreater(len(norm), 0)

    def test_10_shortcut_auditor_detects_leakage(self):
        """O auditor deve detectar quando um metadado separa perfeitamente as classes"""
        rng = np.random.RandomState(42)
        n = 120
        y = np.array([0] * (n // 2) + [1] * (n // 2))
        # Fake tem textos muito curtos; real, muito longos (atalho de comprimento)
        texts = [
            "noticia curta" if label == 1 else ("palavra " * 400) + "noticia longa"
            for label in y
        ]
        order = rng.permutation(n)
        y, texts = y[order], [texts[i] for i in order]
        auditor = ShortcutAuditor(include_length=True, threshold=0.60)
        result = auditor.audit(texts, y, train_idx=np.arange(0, 80), test_idx=np.arange(80, 120))

        self.assertGreater(result["accuracy"], 0.90)
        self.assertTrue(result["leakage_flag"])
        self.assertIn(result["severity"], {"alto", "critico"})
        self.assertIn("accuracy", result)

    def test_11_length_matched_subset_balances_lengths(self):
        """O pareamento por comprimento deve equilibrar as faixas entre as classes"""
        base_lengths = [200, 220, 240, 260, 280, 2000, 2200, 2400, 2600, 2800]
        lengths = base_lengths + base_lengths
        labels = [1] * len(base_lengths) + [0] * len(base_lengths)
        selected = ShortcutAuditor.length_matched_indices(
            lengths, np.array(labels), n_bins=2, n_per_class_per_bin=4, random_state=42
        )
        self.assertGreater(len(selected), 0)
        self.assertEqual(int(np.sum(np.array(labels)[selected] == 0)),
                         int(np.sum(np.array(labels)[selected] == 1)))

    def test_12_shortcut_feature_extractor_shapes(self):
        """Extrator deve produzir features com e sem comprimento de forma consistente"""
        texts = ["texto curto", "um texto bem maior com números 123 e URL"]
        for include_length in (True, False):
            X, names = ShortcutFeatureExtractor(include_length=include_length).transform(texts)
            self.assertEqual(X.shape[0], len(texts))
            self.assertEqual(X.shape[1], len(names))
            self.assertEqual(names[0] == "char_len", include_length)

    @staticmethod
    def _write_ood_csv(path):
        rows = [
            {"title": "Boato sobre vacina", "text_news": "Mensagem falsa diz que vacina implanta chip.", "rating": "['boato']", "source_name": "A"},
            {"title": "Notícia falsa", "text_news": "Texto enganoso circula nas redes sociais.", "rating": "['falso']", "source_name": "B"},
            {"title": "Fato comprovado", "text_news": "Checagem confirma que o dado é verdadeiro.", "rating": "['verdadeiro']", "source_name": "C"},
            {"title": "Informação ambígua", "text_news": "Conteúdo com classificação incerta.", "rating": "['de olho']", "source_name": "D"},
        ]
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, delimiter=";",
                fieldnames=["url", "source_name", "title", "subtitle", "publication_date",
                            "text_news", "image_link", "video_link", "authors", "categories",
                            "tags", "obtained_at", "rating"],
            )
            writer.writeheader()
            for row in rows:
                full = {key: "" for key in writer.fieldnames}
                full.update(row)
                writer.writerow(full)

    def test_13_ood_loading_strict_labels(self):
        """OOD estrito deve ignorar ratings ambíguos em vez de rotulá-los como fake"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ood.csv")
            self._write_ood_csv(path)
            texts, labels = DatasetHandler.load_out_of_domain_dataset(
                path, balance_classes=False, strict_labels=True
            )
            self.assertEqual(len(texts), 3)
            self.assertEqual(int(np.sum(labels == 1)), 2)
            self.assertEqual(int(np.sum(labels == 0)), 1)

    def test_14_ood_evaluator_runs(self):
        """O avaliador OOD deve gerar métricas para MLP e baseline sem reajustar o embedding"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ood.csv")
            self._write_ood_csv(path)

            fake_texts = [
                "vacina causa efeito colateral segundo boato falso",
                "mensagem enganosa circula nas redes sociais",
                "alerta falso diz que remédio cura tudo",
                "boato inventado se espalha rapidamente",
                "notícia falsa afirma conspiração sem provas",
                "texto enganoso distorce os dados oficiais",
                "corrente falsa promete milagre da saúde",
                "postagem fake acusa autoridade sem evidência",
                "rumor falso sobre economia assusta a população",
                "história inventada vira viral nas redes",
            ]
            real_texts = [
                "checagem confirma informação verdadeira e comprovada",
                "dado oficial foi confirmado pela autoridade",
                "estudo científico aponta resultado consistente",
                "relatório do governo apresenta números verificados",
                "reportagem ouviu especialistas e confirmou os fatos",
                "agência oficial publicou nota com dados corretos",
                "pesquisa comprovada foi revisada por pares",
                "documento verdadeiro foi obtido e conferido",
                "fonte oficial confirmou a informação nesta data",
                "levantamento verificou os dados divulgados",
            ]
            train_texts = fake_texts + real_texts
            train_y = np.array([1] * len(fake_texts) + [0] * len(real_texts))
            emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=8)
            emb_train = emb_gen.fit_transform(train_texts)
            fp_gen = FingerprintGenerator(hash_sizes=[64])
            sim_train = fp_gen.generate_simhash_matrix(train_texts, bits=64)
            X_train = NewsMLPClassifier.concatenate_features(sim_train, emb_train)

            mlp = NewsMLPClassifier(
                hidden_layer_sizes=(8,), max_iter=20, random_state=42, early_stopping=False
            )
            mlp.fit(X_train, train_y, verbose=False)
            baseline = BaselineModel(model_type="logistic_regression")
            baseline.fit(train_texts, train_y)

            evaluator = OODEvaluator(
                normalizer=self.normalizer,
                fingerprint_generator=fp_gen,
                embedding_generator=emb_gen,
                fingerprint_bits=64,
            )
            result = evaluator.evaluate(path, mlp, baseline, max_samples=10, length_matched=False)
            self.assertIsNotNone(result)
            self.assertIn("accuracy", result["mlp"])
            self.assertIn("accuracy", result["baseline"])
            self.assertIn("RELATÓRIO OUT-OF-DOMAIN", OODEvaluator.format_report(result))

    @staticmethod
    def _write_fake_recogna_csv(path):
        fields = ["Titulo", "Subtitulo", "Noticia", "Categoria", "Data", "Autor", "URL", "Classe"]
        rows = [
            {
                "Titulo": "Papa Francisco foi preso #boato",
                "Subtitulo": "Boato – Ocorreu um apagão no Vaticano.",
                "Noticia": "o papa francisco preso acusação tráfico crianças e fraudes",
                "Categoria": "religiao", "Data": "11/01/2021", "Autor": "Checagem",
                "URL": "https://www.boatos.org/papa.html", "Classe": "0",
            },
            {
                "Titulo": "É falso que vacina implanta chip",
                "Subtitulo": "Isso é falso.",
                "Noticia": "mensagem enganosa circula redes sociais sobre vacina e chip",
                "Categoria": "saude", "Data": "10/01/2021", "Autor": "Checagem",
                "URL": "https://www.e-farsas.com/vacina.html", "Classe": "0",
            },
            {
                "Titulo": "Governo anuncia novas medidas econômicas",
                "Subtitulo": "Pacote será detalhado na sexta-feira.",
                "Noticia": "o ministério da economia anunciar novas medidas para o país",
                "Categoria": "economia", "Data": "09/01/2021", "Autor": "Redação",
                "URL": "https://noticias.uol.com.br/economia.html", "Classe": "1",
            },
            {
                "Titulo": "Pesquisa aponta melhora na saúde pública",
                "Subtitulo": "",
                "Noticia": "estudo divulgado nesta semana aponta melhora nos indicadores",
                "Categoria": "saude", "Data": "08/01/2021", "Autor": "Redação",
                "URL": "https://g1.globo.com/saude.html", "Classe": "1",
            },
            {
                "Titulo": "Linha inválida sem rótulo",
                "Subtitulo": "", "Noticia": "texto sem classe definida no csv",
                "Categoria": "", "Data": "", "Autor": "", "URL": "", "Classe": "",
            },
            {
                "Titulo": "Curto", "Subtitulo": "", "Noticia": "curto",
                "Categoria": "", "Data": "", "Autor": "", "URL": "", "Classe": "0",
            },
        ]
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def test_15_fake_recogna_loading_and_label_inversion(self):
        """FakeRecogna deve ler BOM, inverter Classe 0/1 e concatenar os campos de texto"""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "FakeRecogna.csv")
            self._write_fake_recogna_csv(path)
            samples = DatasetHandler.load_fake_recogna_corpus(path)

            self.assertEqual(len(samples), 4)
            self.assertEqual(sum(s["label"] == 1 for s in samples), 2)
            self.assertEqual(sum(s["label"] == 0 for s in samples), 2)
            self.assertTrue(all(s["source"] == "fakerecogna" for s in samples))
            self.assertEqual(len({s["pair_id"] for s in samples}), 4)
            self.assertTrue(all("Papa" in s["text"] or "Governo" in s["text"]
                                or "Pesquisa" in s["text"] or "vacina" in s["text"]
                                for s in samples))

            capped = DatasetHandler.load_fake_recogna_corpus(path, max_samples_per_class=1)
            self.assertEqual(len(capped), 2)
            self.assertEqual(sum(s["label"] == 1 for s in capped), 1)
            self.assertEqual(sum(s["label"] == 0 for s in capped), 1)

    def test_16_normalizer_removes_fake_recogna_verdict_artifacts(self):
        """Marcadores de veredito do FakeRecogna devem sumir na normalização label-blind"""
        text = (
            "#boato Papa é preso. Boato – Isso é falso. "
            "É falso que o governo tenha criado um imposto novo. "
            "A notícia verdadeira segue com o conteúdo."
        )
        norm = NewsNormalizer(aggressive=True).normalize_news(text)

        for artifact in ["#boato", "boato", "isso e falso", "e falso que"]:
            self.assertNotIn(artifact, norm)
        self.assertIn("governo", norm)
        self.assertIn("imposto", norm)

    def test_17_source_stratified_group_split(self):
        """O split por (rótulo, fonte) deve manter Fake.br e FakeRecogna em treino e teste"""
        samples = []
        sources = []
        for source in ("fake.br", "fakerecogna"):
            for label in (0, 1):
                for i in range(100):
                    samples.append({"text": f"{source} texto {label} {i}", "label": label})
                    sources.append(source)
        group_ids = np.arange(len(samples))
        sources = np.array(sources)

        train_idx, test_idx = DatasetHandler.split_stratified_group(
            samples, group_ids, test_size=0.2, random_state=42, source_ids=sources
        )

        self.assertEqual(len(set(group_ids[train_idx]).intersection(set(group_ids[test_idx]))), 0)
        for source in ("fake.br", "fakerecogna"):
            self.assertGreater(int(np.sum(sources[train_idx] == source)), 0)
            self.assertGreater(int(np.sum(sources[test_idx] == source)), 0)
            train_labels = {samples[i]["label"] for i in train_idx if sources[i] == source}
            test_labels = {samples[i]["label"] for i in test_idx if sources[i] == source}
            self.assertEqual(train_labels, {0, 1})
            self.assertEqual(test_labels, {0, 1})

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 EXECUTANDO BATERIA DE TESTES DO PIPELINE")
    print("=" * 60)
    unittest.main(verbosity=2)
