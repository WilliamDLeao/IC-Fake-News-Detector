import re
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ShortcutFeatureExtractor:
    """
    Extrai APENAS pistas de atalho (estilo, formato e origem) — nunca o conteúdo lexical.

    Duas visões são suportadas:

    - include_length=True  -> "metadados": comprimento, contagem de tokens, pontuação,
      caixa alta, dígitos, URLs etc. Serve para medir o vazamento total, incluindo o
      confundidor de comprimento (que o pré-processamento de texto NÃO consegue remover).
    - include_length=False -> "artefatos": as mesmas pistas normalizadas por token, sem
      contagens absolutas. Serve para medir se restaram marcas de fonte/formatação após
      a normalização e deve cair perto de 50% quando o texto é higienizado.
    """

    BOILERPLATE_PATTERNS = [
        (r"leia\s+tamb[eé]m", "boiler_leia_tambem"),
        (r"veja\s+tamb[eé]m", "boiler_veja_tambem"),
        (r"saiba\s+mais", "boiler_saiba_mais"),
        (r"leia\s+mais", "boiler_leia_mais"),
        (r"veja\s+mais", "boiler_veja_mais"),
        (r"compartilhe", "boiler_compartilhe"),
        (r"inscreva", "boiler_inscreva"),
        (r"siga[-\s]?nos", "boiler_siga_nos"),
        (r"clique", "boiler_clique"),
        (r"assista", "boiler_assista"),
        (r"ou[cç]a", "boiler_ouca"),
        (r"publicidade", "boiler_publicidade"),
        (r"continua\s+ap[oó]s", "boiler_continua"),
        (r"fonte\s*:", "boiler_fonte"),
        (r"foto\s*:", "boiler_foto"),
        (r"imagem\s*:", "boiler_imagem"),
        (r"cr[eé]dito", "boiler_credito"),
        (r"reprodu[cç][aã]o", "boiler_reproducao"),
        (r"por\s+reda[cç][aã]o", "boiler_redacao"),
        (r"da\s+reda[cç][aã]o", "boiler_redacao"),
        (r"boa\s+leitura", "boiler_boa_leitura"),
    ]

    OUTLET_PATTERNS = [
        r"\bg1\b", r"\bfolha\b", r"\bfolhapress\b", r"\bestad[aã]o\b",
        r"\breuters\b", r"\bafp\b", r"\befe\b", r"\bbbc\b", r"\bglobo\b",
        r"\bag[eê]ncia\s+brasil\b", r"\bboatos\.org\b", r"\baos\s+fatos\b",
        r"\blupa\b", r"\bcomprova\b", r"\bfato\s+ou\s+fake\b",
    ]

    def __init__(self, include_length: bool = True):
        self.include_length = include_length

    @staticmethod
    def _safe_div(num: float, den: float) -> float:
        return float(num) / float(den) if den else 0.0

    def transform(self, texts):
        texts = list(texts)
        rows = []
        for text in texts:
            text = text if isinstance(text, str) else ""
            lower = text.lower()
            words = re.findall(r"\w+", lower, flags=re.UNICODE)
            n_words = max(1, len(words))
            n_chars = max(1, len(text))
            n_letters = max(1, sum(ch.isalpha() for ch in text))

            boilerplate_hits = sum(len(re.findall(p, lower)) for p, _ in self.BOILERPLATE_PATTERNS)
            outlet_hits = sum(len(re.findall(p, lower)) for p in self.OUTLET_PATTERNS)

            punctuation = re.findall(r"[^\w\s]", text)
            n_punct = len(punctuation)

            base = [
                self._safe_div(sum(ch.isupper() for ch in text), n_letters),
                self._safe_div(sum(ch.isdigit() for ch in text), n_chars),
                self._safe_div(sum(ord(ch) > 127 for ch in text), n_chars),
                self._safe_div(n_punct, n_words),
                self._safe_div(text.count("!"), n_words),
                self._safe_div(text.count("?"), n_words),
                self._safe_div(text.count(","), n_words),
                self._safe_div(text.count("."), n_words),
                self._safe_div(text.count(";"), n_words),
                self._safe_div(text.count(":"), n_words),
                self._safe_div(text.count('"') + text.count("“") + text.count("”"), n_words),
                self._safe_div(text.count("(") + text.count(")"), n_words),
                self._safe_div(text.count("[") + text.count("]"), n_words),
                self._safe_div(len(re.findall(r"https?://|www\.", lower)), n_words) * 100.0,
                self._safe_div(len(re.findall(r"@\w+", lower)), n_words) * 100.0,
                self._safe_div(len(re.findall(r"#\w+", lower)), n_words) * 100.0,
                self._safe_div(boilerplate_hits, n_words) * 100.0,
                self._safe_div(outlet_hits, n_words) * 100.0,
                self._safe_div(len(re.findall(r"\.{2,}|!{2,}|\?{2,}", text)), n_words) * 100.0,
                self._safe_div(sum(len(w) for w in words), n_words),
            ]
            names = [
                "uppercase_ratio", "digit_ratio", "nonascii_ratio", "punct_per_word",
                "exclam_per_word", "question_per_word", "comma_per_word", "dot_per_word",
                "semicolon_per_word", "colon_per_word", "quote_per_word", "paren_per_word",
                "bracket_per_word", "url_per_100w", "mention_per_100w", "hashtag_per_100w",
                "boilerplate_per_100w", "outlet_per_100w", "repeated_punct_per_100w",
                "mean_word_len",
            ]

            if self.include_length:
                base = [
                    float(len(text)),
                    float(len(words)),
                    self._safe_div(len(set(words)), n_words),
                    float(text.count("\n")),
                    float(sum(1 for ch in text if ch in ".!?")),
                ] + base + [
                    float(boilerplate_hits),
                    float(outlet_hits),
                    float(n_punct),
                ]
                names = [
                    "char_len", "word_count", "unique_word_ratio", "newline_count",
                    "sentence_count",
                ] + names + ["boilerplate_count", "outlet_count", "punctuation_count"]

            rows.append(base)

        return np.asarray(rows, dtype=float), names


class ShortcutAuditor:
    """
    Classificador "só de atalhos": tenta prever fake/real usando apenas metadados e
    artefatos de fonte/formato, sem nenhum vocabulário de conteúdo.

    Interpretação (dados balanceados, linha de base = 50%):
      <= 55%  -> baixo: pouca pista explorável
      55-65%  -> moderado: investigar as features do topo
      65-80%  -> alto: vazamento de estilo relevante
      > 80%   -> crítico: o dataset codifica a origem, não a veracidade
    """

    def __init__(
        self,
        include_length: bool = True,
        model: str = "logistic_regression",
        random_state: int = 42,
        threshold: float = 0.60,
    ):
        self.include_length = include_length
        self.model = model.lower()
        self.random_state = random_state
        self.threshold = threshold

    def _build_model(self):
        if self.model == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=self.random_state,
                n_jobs=-1,
            )
        else:
            estimator = LogisticRegression(max_iter=2000, random_state=self.random_state)
        return make_pipeline(StandardScaler(), estimator)

    def _split_predictions(self, X, y, train_idx, test_idx):
        clf = self._build_model()
        clf.fit(X[train_idx], y[train_idx])
        y_pred = clf.predict(X[test_idx])
        try:
            y_proba = clf.predict_proba(X[test_idx])[:, 1]
        except Exception:
            y_proba = None
        return clf, y_pred, y_proba

    def _cv_predictions(self, X, y, groups, cv):
        clf = self._build_model()
        n_splits = min(cv, int(np.bincount(y).min()))
        n_splits = max(2, n_splits)
        if groups is not None:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        proba = cross_val_predict(
            clf, X, y, cv=splitter, groups=groups, method="predict_proba", n_jobs=1
        )
        return clf.fit(X, y), (proba[:, 1] >= 0.5).astype(int), proba[:, 1]

    def audit(self, texts, y, train_idx=None, test_idx=None, groups=None, cv: int = 5) -> dict:
        extractor = ShortcutFeatureExtractor(include_length=self.include_length)
        X, names = extractor.transform(texts)
        y = np.asarray(y, dtype=int)

        if train_idx is not None and test_idx is not None:
            clf, y_pred, y_proba = self._split_predictions(X, y, np.asarray(train_idx), np.asarray(test_idx))
            y_eval = y[np.asarray(test_idx)]
            protocol = "split"
        else:
            clf, y_pred, y_proba = self._cv_predictions(X, y, groups, cv)
            y_eval = y
            protocol = "cross_validation"

        accuracy = accuracy_score(y_eval, y_pred)
        balanced_accuracy = balanced_accuracy_score(y_eval, y_pred)
        f1 = f1_score(y_eval, y_pred, average="weighted", zero_division=0)
        roc_auc = None
        if y_proba is not None and len(np.unique(y_eval)) == 2:
            roc_auc = roc_auc_score(y_eval, y_proba)

        mean_real = X[y == 0].mean(axis=0) if (y == 0).any() else np.zeros(X.shape[1])
        mean_fake = X[y == 1].mean(axis=0) if (y == 1).any() else np.zeros(X.shape[1])
        pooled_std = X.std(axis=0) + 1e-9
        smd = (mean_fake - mean_real) / pooled_std
        order = np.argsort(np.abs(smd))[::-1]
        feature_diffs = [
            {
                "name": names[i],
                "real_mean": float(mean_real[i]),
                "fake_mean": float(mean_fake[i]),
                "std_mean_diff": float(smd[i]),
            }
            for i in order
        ]

        model_importance = None
        estimator = clf.named_steps.get("logisticregression") or clf.named_steps.get("randomforestclassifier")
        if estimator is not None:
            if hasattr(estimator, "coef_"):
                importance = np.abs(estimator.coef_[0])
            elif hasattr(estimator, "feature_importances_"):
                importance = estimator.feature_importances_
            else:
                importance = None
            if importance is not None:
                imp_order = np.argsort(importance)[::-1]
                model_importance = [
                    {"name": names[i], "importance": float(importance[i])}
                    for i in imp_order[:15]
                ]

        if accuracy > 0.80:
            severity = "critico"
        elif accuracy > self.threshold + 0.05:
            severity = "alto"
        elif accuracy > 0.55:
            severity = "moderado"
        else:
            severity = "baixo"

        return {
            "scope": "metadados+comprimento" if self.include_length else "artefatos (sem comprimento)",
            "protocol": protocol,
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
            "f1_score_weighted": float(f1),
            "roc_auc": float(roc_auc) if roc_auc is not None else None,
            "n_eval": int(len(y_eval)),
            "severity": severity,
            "leakage_flag": bool(accuracy > self.threshold),
            "top_features": feature_diffs[:12],
            "model_importance": model_importance,
        }

    def format_report(self, result: dict, title: str = "AUDITORIA DE ATALHOS") -> str:
        icons = {"baixo": "✅", "moderado": "⚠️", "alto": "🔶", "critico": "🚨"}
        icon = icons.get(result["severity"], "•")
        lines = [
            "=" * 75,
            f"{icon} {title} — escopo: {result['scope']}",
            "=" * 75,
            f"   Acurácia (só atalhos):        {result['accuracy'] * 100:.2f}%",
            f"   Acurácia balanceada:          {result['balanced_accuracy'] * 100:.2f}%",
            f"   F1 ponderado:                 {result['f1_score_weighted']:.4f}",
        ]
        if result["roc_auc"] is not None:
            lines.append(f"   ROC-AUC:                      {result['roc_auc']:.4f}")
        lines.append(f"   Amostras avaliadas:           {result['n_eval']}")
        lines.append(f"   Nível de risco:               {result['severity'].upper()}")
        if result["leakage_flag"]:
            lines.append("   ⚠️ O modelo só de atalhos está ACIMA do limiar: há vazamento explorável.")
        else:
            lines.append("   ✅ Modelo só de atalhos próximo do acaso: representação higienizada.")

        if result["top_features"]:
            lines.append("   Pistas mais discriminativas (real vs fake, diferença padronizada):")
            for f in result["top_features"][:8]:
                lines.append(
                    f"     - {f['name']:<24} real={f['real_mean']:>10.4f}  "
                    f"fake={f['fake_mean']:>10.4f}  d={f['std_mean_diff']:+.2f}"
                )
        return "\n".join(lines)

    @staticmethod
    def length_matched_indices(
        lengths,
        labels,
        n_bins: int = 5,
        n_per_class_per_bin=None,
        random_state: int = 42,
    ) -> np.ndarray:
        """
        Seleciona um subconjunto em que as distribuições de comprimento de fake e real
        ficam pareadas por faixa (bins) de comprimento. Útil para uma avaliação honesta:
        se o modelo mantém bom desempenho aqui, ele não depende do atalho de tamanho.
        """
        lengths = np.asarray(lengths, dtype=float)
        labels = np.asarray(labels, dtype=int)
        if len(lengths) == 0:
            return np.array([], dtype=int)

        n_bins = max(1, int(n_bins))
        edges = np.quantile(lengths, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        bin_ids = np.clip(np.digitize(lengths, edges[1:-1]), 0, n_bins - 1)

        rng = np.random.RandomState(random_state)
        selected = []
        for b in range(n_bins):
            per_class = [
                np.where((bin_ids == b) & (labels == c))[0] for c in np.unique(labels)
            ]
            if not per_class or any(len(idx) == 0 for idx in per_class):
                continue
            n_take = min(len(idx) for idx in per_class)
            if n_per_class_per_bin is not None:
                n_take = min(n_take, int(n_per_class_per_bin))
            for idx in per_class:
                selected.extend(rng.choice(idx, size=n_take, replace=False).tolist())

        return np.array(sorted(set(selected)), dtype=int)
