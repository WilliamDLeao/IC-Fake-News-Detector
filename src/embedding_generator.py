import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import warnings

class EmbeddingGenerator:
    """
    Gerador de embeddings para representação semântica e contextual de notícias.
    Suporta:
    - TF-IDF + TruncatedSVD (Dense LSA Embeddings) via Scikit-Learn (rápido e offline)
    - SentenceTransformers / HuggingFace (se a biblioteca sentence-transformers estiver instalada)
    """
    def __init__(self, method: str = "tfidf_svd", embedding_dim: int = 128, model_name: str = None):
        """
        :param method: 'tfidf_svd' (padrão) ou 'sentence_transformer'
        :param embedding_dim: Dimensão do embedding gerado (para tfidf_svd)
        :param model_name: Nome do modelo HuggingFace (se usar sentence_transformer)
        """
        self.method = method.lower()
        self.embedding_dim = embedding_dim
        self.model_name = model_name or "paraphrase-multilingual-MiniLM-L12-v2"
        self.st_model = None
        self.vectorizer = None
        self.svd = None
        
        if self.method == "sentence_transformer":
            self._init_sentence_transformer()
        elif self.method == "tfidf_svd":
            self.vectorizer = TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            self.svd = TruncatedSVD(
                n_components=self.embedding_dim,
                random_state=42
            )

    def _init_sentence_transformer(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.st_model = SentenceTransformer(self.model_name)
        except ImportError:
            warnings.warn(
                "sentence-transformers não encontrado. Alternando automaticamente para TF-IDF + TruncatedSVD."
            )
            self.method = "tfidf_svd"
            self.vectorizer = TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
            self.svd = TruncatedSVD(
                n_components=self.embedding_dim,
                random_state=42
            )

    def fit_transform(self, texts: list) -> np.ndarray:
        """
        Ajusta o gerador de embeddings (se necessário) e retorna os vetores de embedding.
        """
        if self.method == "sentence_transformer" and self.st_model is not None:
            embeddings = self.st_model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            return embeddings.astype(np.float32)
        else:
            # TF-IDF + SVD (LSA)
            tfidf_matrix = self.vectorizer.fit_transform(texts)
<<<<<<< HEAD
            # Garantir que n_components <= min(n_samples, n_features)
            n_samples, n_features = tfidf_matrix.shape
            max_components = min(n_samples - 1, n_features - 1, self.embedding_dim)
            if max_components < self.embedding_dim and max_components > 0:
                self.svd = TruncatedSVD(n_components=max_components, random_state=42)
                
            embeddings = self.svd.fit_transform(tfidf_matrix)
=======
            n_samples, n_features = tfidf_matrix.shape
            max_components = min(n_samples - 1, n_features - 1, self.embedding_dim)
            if max_components > 0:
                if max_components < self.embedding_dim:
                    self.svd = TruncatedSVD(n_components=max_components, random_state=42)
                embeddings = self.svd.fit_transform(tfidf_matrix)
            else:
                # Caso extremo (1 amostra ou vocabulário insuficiente para redução SVD)
                embeddings = np.zeros((n_samples, self.embedding_dim), dtype=np.float32)
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
            return embeddings.astype(np.float32)

    def transform(self, texts: list) -> np.ndarray:
        """
        Gera embeddings para novos textos utilizando o modelo já ajustado.
        """
        if self.method == "sentence_transformer" and self.st_model is not None:
            embeddings = self.st_model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            return embeddings.astype(np.float32)
        else:
            tfidf_matrix = self.vectorizer.transform(texts)
            embeddings = self.svd.transform(tfidf_matrix)
            return embeddings.astype(np.float32)
