import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix
)

class BaselineModel:
    """
    Modelos de Baseline clássicos para detecção de Fake News:
    1. TF-IDF + Regressão Logística (Baseline primário forte)
    2. TF-IDF + Naive Bayes Multinomial (Baseline probabilístico tradicional)
    
    Permite avaliar se a representação híbrida (SimHash + Embedding + MLP) agrega ganho real
    em relação a abordagens lineares padrão de NLP.
    """
    def __init__(self, model_type: str = "logistic_regression", max_features: int = 10000, ngram_range=(1, 2), random_state: int = 42):
        self.model_type = model_type.lower()
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True
        )
        if self.model_type == "logistic_regression":
            self.classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)
        elif self.model_type == "naive_bayes":
            self.classifier = MultinomialNB(alpha=1.0)
        else:
            raise ValueError(f"Modelo não suportado: {model_type}. Escolha 'logistic_regression' ou 'naive_bayes'.")

        self.is_fitted = False
        self.training_time = 0.0

    def fit(self, texts: list, y: np.ndarray):
        start = time.time()
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, y)
        self.training_time = time.time() - start
        self.is_fitted = True
        return self

    def predict(self, texts: list) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("O baseline precisa ser ajustado com fit() antes de predict().")
        X = self.vectorizer.transform(texts)
        return self.classifier.predict(X)

    def predict_proba(self, texts: list) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("O baseline precisa ser ajustado com fit() antes de predict_proba().")
        X = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X)

    def top_discriminative_features(self, n: int = 15):
        """
        Retorna os termos com maior peso para Fake (coeficiente positivo) e Real (negativo).
        Serve como auditoria de possíveis marcas de fonte residuais no texto normalizado.
        """
        if not self.is_fitted:
            raise ValueError("O baseline precisa ser ajustado com fit() antes da auditoria.")
        names = self.vectorizer.get_feature_names_out()

        if hasattr(self.classifier, "coef_"):
            weights = self.classifier.coef_[0]
        elif hasattr(self.classifier, "feature_log_prob_"):
            weights = self.classifier.feature_log_prob_[1] - self.classifier.feature_log_prob_[0]
        else:
            return [], []

        order = np.argsort(weights)
        real_terms = [(names[i], float(weights[i])) for i in order[:n]]
        fake_terms = [(names[i], float(weights[i])) for i in order[-n:][::-1]]
        return fake_terms, real_terms

    def evaluate(self, texts_test: list, y_test: np.ndarray) -> dict:
        """
        Avalia o baseline e calcula métricas completas com Intervalo de Confiança 95% para a acurácia.
        """
        start_inf = time.time()
        y_pred = self.predict(texts_test)
        inf_time = time.time() - start_inf
        n_samples = len(y_test)
        latency_ms = (inf_time / n_samples * 1000) if n_samples > 0 else 0

        y_proba = None
        roc_auc = None
        try:
            y_proba = self.predict_proba(texts_test)
            if y_proba.shape[1] == 2 and len(np.unique(y_test)) == 2:
                roc_auc = roc_auc_score(y_test, y_proba[:, 1])
        except Exception:
            pass

        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
        prec_w = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec_w = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        # Intervalo de Confiança 95% para Acurácia (Wilson / Aproximação Normal)
        z = 1.96
        margin_error = z * np.sqrt((acc * (1 - acc)) / n_samples) if n_samples > 0 else 0.0
        ci_lower = max(0.0, acc - margin_error)
        ci_upper = min(1.0, acc + margin_error)

        return {
            'model_name': f"Baseline ({'Regressão Logística' if self.model_type == 'logistic_regression' else 'Naive Bayes'})",
            'accuracy': acc,
            'accuracy_ci95': (ci_lower, ci_upper),
            'accuracy_margin_error': margin_error,
            'balanced_accuracy': bal_acc,
            'f1_score_weighted': f1_w,
            'f1_score_macro': f1_macro,
            'precision_weighted': prec_w,
            'recall_weighted': rec_w,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'training_time': self.training_time,
            'inference_time': inf_time,
            'latency_ms': latency_ms,
            'n_test_samples': n_samples
        }
