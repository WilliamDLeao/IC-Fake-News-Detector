import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

class NewsMLPClassifier:
    """
    Classificador MLP (Multilayer Perceptron) que recebe vetores concatenados de:
    - Assinatura binária SimHash
    - Embedding denso / semântico
    """
    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42,
        normalize_features=True
    ):
        self.mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1
        )
        self.scaler = StandardScaler() if normalize_features else None
        self.is_fitted = False

    @staticmethod
    def concatenate_features(simhash_features: np.ndarray, embedding_features: np.ndarray) -> np.ndarray:
        """
        Concatena a assinatura binária da SimHash com o vetor de embedding.
        :param simhash_features: Matriz de assinaturas SimHash (N, D_simhash)
        :param embedding_features: Matriz de embeddings (N, D_embedding)
        :return: Matriz concatenada (N, D_simhash + D_embedding)
        """
        if simhash_features.ndim == 1:
            simhash_features = simhash_features.reshape(1, -1)
        if embedding_features.ndim == 1:
            embedding_features = embedding_features.reshape(1, -1)
            
        combined = np.hstack([simhash_features, embedding_features])
        return combined

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Ajusta o escalador (se habilitado) e treina a MLP.
        """
        if self.scaler is not None:
            X = self.scaler.fit_transform(X)
        self.mlp.fit(X, y)
        self.is_fitted = True
        return self

    def train_and_evaluate(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2):
        """
        Divide os dados em treino/teste, treina a MLP e imprime relatório completo de métricas.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
        )

        print(f"\n🧠 Treinando MLP...")
        print(f"   - Dimensão total das features: {X.shape[1]}")
        print(f"   - Amostras de Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")
        print(f"   - Arquitetura das camadas ocultas: {self.mlp.hidden_layer_sizes}")

        if self.scaler is not None:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test

        self.mlp.fit(X_train_scaled, y_train)
        self.is_fitted = True

        y_pred = self.mlp.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        labels_present = [0, 1] if set(np.unique(y)).issubset({0, 1}) else np.unique(y)
        cm = confusion_matrix(y_test, y_pred, labels=labels_present)
        report = classification_report(y_test, y_pred, zero_division=0)

        print("\n" + "=" * 50)
        print("📊 RESULTADOS DA AVALIAÇÃO DA MLP")
        print("=" * 50)
        print(f"🎯 Acurácia: {acc * 100:.2f}%")
        print(f"🏆 F1-Score (Ponderado): {f1:.4f}")
        print("\n📋 Relatório de Classificação:")
        print(report)
        print("🔢 Matriz de Confusão:")
        print(cm)
        print("=" * 50)

        return {
            'accuracy': acc,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report,
            'model': self.mlp
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("O modelo precisa ser treinado antes de realizar predições.")
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.mlp.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("O modelo precisa ser treinado antes de realizar predições.")
        if self.scaler is not None:
            X = self.scaler.transform(X)
        return self.mlp.predict_proba(X)
