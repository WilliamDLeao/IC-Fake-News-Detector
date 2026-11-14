import time
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    matthews_corrcoef,
    cohen_kappa_score
)
from sklearn.preprocessing import StandardScaler

class NewsMLPClassifier:
    """
    Classificador MLP (Multilayer Perceptron) que recebe vetores concatenados de:
    - Assinatura binária SimHash
    - Embedding denso / semântico
    
    Fornece métricas detalhadas de aprendizado, convergência, generalização e classificação.
    """
    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42,
        normalize_features=True,
        early_stopping=True,
        validation_fraction=0.1
    ):
        self.mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction
        )
        self.scaler = StandardScaler() if normalize_features else None
        self.is_fitted = False
        self.training_history = {}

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
        Ajusta o escalador (se habilitado) e treina a MLP registrando tempo e histórico.
        """
        start_time = time.time()
        if self.scaler is not None:
            X = self.scaler.fit_transform(X)

        # Scikit-learn requer pelo menos 2 amostras por classe para early_stopping estratificado
        unique_cls, counts = np.unique(y, return_counts=True)
        if len(unique_cls) < 2 or np.min(counts) < 2:
            self.mlp.early_stopping = False

        self.mlp.fit(X, y)
        self.is_fitted = True
        train_time = time.time() - start_time

        self.training_history = {
            'train_time_seconds': train_time,
            'n_iter': getattr(self.mlp, 'n_iter_', None),
            'final_loss': getattr(self.mlp, 'loss_', None),
            'loss_curve': getattr(self.mlp, 'loss_curve_', []),
            'validation_scores': getattr(self.mlp, 'validation_scores_', []),
            'best_validation_score': getattr(self.mlp, 'best_validation_score_', None),
        }
        return self

    def compute_detailed_metrics(self, X_test: np.ndarray, y_test: np.ndarray, X_train: np.ndarray = None, y_train: np.ndarray = None) -> dict:
        """
        Calcula o conjunto completo de métricas de aprendizado e classificação.
        """
        if not self.is_fitted:
            raise ValueError("O modelo precisa ser treinado antes de calcular métricas.")

        # Escalonamento dos dados de teste
        X_test_scaled = self.scaler.transform(X_test) if self.scaler is not None else X_test
        
        # Medição de tempo de inferência
        start_inf = time.time()
        y_pred = self.mlp.predict(X_test_scaled)
        inference_time = time.time() - start_inf
        samples_count = len(y_test)
        latency_ms = (inference_time / samples_count * 1000) if samples_count > 0 else 0
        throughput = (samples_count / inference_time) if inference_time > 0 else 0

        # Probabilidades
        try:
            y_proba = self.mlp.predict_proba(X_test_scaled)
            has_proba = True
        except Exception:
            y_proba = None
            has_proba = False

        # 1. Métricas Globais de Classificação
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
        f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)
        
        prec_w = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
        
        rec_w = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)

        mcc = matthews_corrcoef(y_test, y_pred) if len(np.unique(y_test)) > 1 else 0.0
        kappa = cohen_kappa_score(y_test, y_pred) if len(np.unique(y_test)) > 1 else 0.0

        # Matriz de Confusão e Derivados
        unique_labels = sorted(list(set(y_test) | set(y_pred)))
        labels_eval = [0, 1] if set(unique_labels).issubset({0, 1}) else unique_labels
        cm = confusion_matrix(y_test, y_pred, labels=labels_eval)

        # Para classificação binária (0 = Real / Fato, 1 = Fake / Desinformação)
        specificity = None
        fpr = None
        fnr = None
        fdr = None
        npv = None
        f1_binary = None
        prec_binary = None
        rec_binary = None

        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False Positive Rate
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # False Negative Rate
            fdr = fp / (tp + fp) if (tp + fp) > 0 else 0.0  # False Discovery Rate
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0  # Negative Predictive Value
            f1_binary = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
            prec_binary = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
            rec_binary = recall_score(y_test, y_pred, pos_label=1, zero_division=0)

        # Métricas probabilísticas (ROC AUC, PR AUC, Log Loss, Brier Score)
        roc_auc = None
        pr_auc = None
        test_log_loss = None
        brier = None

        if has_proba and len(np.unique(y_test)) > 1:
            try:
                if y_proba.shape[1] == 2:
                    y_score = y_proba[:, 1]
                    roc_auc = roc_auc_score(y_test, y_score)
                    pr_auc = average_precision_score(y_test, y_score)
                    brier = brier_score_loss(y_test, y_score)
                else:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
                    
                test_log_loss = log_loss(y_test, y_proba)
            except Exception:
                pass

        # 2. Generalização (Treino vs Teste - Análise de Overfitting / Gap)
        generalization_gap = {}
        if X_train is not None and y_train is not None:
            X_train_scaled = self.scaler.transform(X_train) if self.scaler is not None else X_train
            y_train_pred = self.mlp.predict(X_train_scaled)
            train_acc = accuracy_score(y_train, y_train_pred)
            train_f1 = f1_score(y_train, y_train_pred, average='weighted', zero_division=0)
            generalization_gap = {
                'train_accuracy': train_acc,
                'test_accuracy': acc,
                'accuracy_gap': train_acc - acc,
                'train_f1': train_f1,
                'test_f1': f1_w,
                'f1_gap': train_f1 - f1_w
            }

        # 3. Dinâmica de Aprendizado (Curva de Perda / Otimização da MLP)
        loss_curve = getattr(self.mlp, 'loss_curve_', [])
        loss_reduction_pct = 0.0
        if loss_curve and len(loss_curve) > 1 and loss_curve[0] > 0:
            loss_reduction_pct = ((loss_curve[0] - loss_curve[-1]) / loss_curve[0]) * 100

        learning_dynamics = {
            'iterations_completed': getattr(self.mlp, 'n_iter_', None),
            'max_iter': self.mlp.max_iter,
            'early_stopping_triggered': getattr(self.mlp, 'n_iter_', 0) < self.mlp.max_iter,
            'initial_loss': loss_curve[0] if loss_curve else None,
            'final_train_loss': getattr(self.mlp, 'loss_', None),
            'loss_reduction_percent': loss_reduction_pct,
            'loss_curve': loss_curve,
            'validation_scores': getattr(self.mlp, 'validation_scores_', []),
            'best_validation_score': getattr(self.mlp, 'best_validation_score_', None),
            'learning_rate_final': getattr(self.mlp, '_current_rate', None),
        }

        # 4. Eficiência Computacional
        efficiency = {
            'training_time_seconds': self.training_history.get('train_time_seconds', 0.0),
            'inference_time_seconds': inference_time,
            'latency_ms_per_sample': latency_ms,
            'throughput_samples_per_sec': throughput,
            'test_samples_evaluated': samples_count
        }

        # 5. Relatório de Classificação por classe em dicionário e texto
        report_text = classification_report(y_test, y_pred, zero_division=0)
        report_dict = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

        metrics = {
            # Desempenho geral
            'accuracy': acc,
            'balanced_accuracy': bal_acc,
            'f1_score': f1_w,  # Retrocompatibilidade
            'f1_score_weighted': f1_w,
            'f1_score_macro': f1_macro,
            'f1_score_micro': f1_micro,
            'f1_score_binary': f1_binary,
            'precision_weighted': prec_w,
            'precision_macro': prec_macro,
            'precision_binary': prec_binary,
            'recall_weighted': rec_w,
            'recall_macro': rec_macro,
            'recall_binary_sensitivity': rec_binary,
            'specificity': specificity,
            'mcc': mcc,
            'cohen_kappa': kappa,
            'roc_auc': roc_auc,
            'pr_auc_avg_precision': pr_auc,
            'log_loss': test_log_loss,
            'brier_score': brier,
            # Matriz e Erros
            'confusion_matrix': cm,
            'fpr': fpr,
            'fnr': fnr,
            'fdr': fdr,
            'npv': npv,
            # Relatórios
            'classification_report': report_text,  # Retrocompatibilidade
            'classification_report_text': report_text,
            'classification_report_dict': report_dict,
            # Aprendizado, Generalização e Eficiência
            'learning_dynamics': learning_dynamics,
            'generalization_gap': generalization_gap,
            'efficiency': efficiency
        }

        return metrics

    def print_metrics_dashboard(self, metrics: dict, title: str = "RELATÓRIO COMPLETO DE APRENDIZADO E AVALIAÇÃO DA MLP"):
        """
        Exibe um dashboard textual rico e detalhado com todas as métricas calculadas.
        """
        print("\n" + "=" * 70)
        print(f"📊 {title}")
        print("=" * 70)

        # 1. Visão Geral de Performance
        print("\n🏆 1. MÉTRICAS GERAIS DE DESEMPENHO (CLASSIFICAÇÃO):")
        print(f"   🎯 Acurácia Global (Accuracy):            {metrics['accuracy'] * 100:.2f}%")
        print(f"   ⚖️ Acurácia Balanceada (Balanced Acc):     {metrics['balanced_accuracy'] * 100:.2f}%")
        print(f"   ⭐ F1-Score (Ponderado / Weighted):       {metrics['f1_score_weighted']:.4f}")
        print(f"   ⭐ F1-Score (Macro Avg):                  {metrics['f1_score_macro']:.4f}")
        if metrics['f1_score_binary'] is not None:
            print(f"   ⭐ F1-Score (Classe Fake / Positiva):     {metrics['f1_score_binary']:.4f}")
        print(f"   🎯 Precisão (Weighted / Macro):           {metrics['precision_weighted']:.4f} / {metrics['precision_macro']:.4f}")
        print(f"   🔍 Recall / Sensibilidade (Weighted/Macro):{metrics['recall_weighted']:.4f} / {metrics['recall_macro']:.4f}")
        if metrics['specificity'] is not None:
            print(f"   🛡️ Especificidade (Verdadeiros Reais):    {metrics['specificity'] * 100:.2f}%")
        print(f"   📐 Coeficiente MCC (Matthews):            {metrics['mcc']:.4f} (-1 a +1)")
        print(f"   🤝 Índice Kappa de Cohen:                 {metrics['cohen_kappa']:.4f}")

        # 2. Métricas Probabilísticas e Curvas
        print("\n📈 2. MÉTRICAS PROBABILÍSTICAS & CALIBRAÇÃO:")
        if metrics['roc_auc'] is not None:
            print(f"   🌀 ROC-AUC Score:                         {metrics['roc_auc']:.4f}")
        else:
            print("   🌀 ROC-AUC Score:                         N/A")
        if metrics['pr_auc_avg_precision'] is not None:
            print(f"   📊 PR-AUC / Average Precision (AP):       {metrics['pr_auc_avg_precision']:.4f}")
        if metrics['log_loss'] is not None:
            print(f"   📉 Test Log-Loss (Cross-Entropy):         {metrics['log_loss']:.4f}")
        if metrics['brier_score'] is not None:
            print(f"   🎯 Brier Score (Calibração Proba):        {metrics['brier_score']:.4f} (0 = perfeito)")

        # 3. Dinâmica do Aprendizado e Convergência da MLP
        ld = metrics.get('learning_dynamics', {})
        print("\n🧠 3. DINÂMICA DE APRENDIZADO & CONVERGÊNCIA DA MLP:")
        print(f"   🔄 Iterações Executadas:                  {ld.get('iterations_completed')} / {ld.get('max_iter')}")
        print(f"   🛑 Early Stopping Acionado:               {'Sim (Convergiu antes do limite)' if ld.get('early_stopping_triggered') else 'Não (Atingiu max_iter)'}")
        if ld.get('initial_loss') is not None and ld.get('final_train_loss') is not None:
            print(f"   📉 Loss Inicial de Treinamento:           {ld.get('initial_loss'):.6f}")
            print(f"   📉 Loss Final de Treinamento:             {ld.get('final_train_loss'):.6f}")
            print(f"   📉 Redução da Perda (Loss Reduction):     {ld.get('loss_reduction_percent'):.2f}%")
        if ld.get('best_validation_score') is not None:
            print(f"   ✨ Melhor Score de Validação Interna:     {ld.get('best_validation_score'):.4f}")

        # 4. Diagnóstico de Overfitting / Gap de Generalização
        gap = metrics.get('generalization_gap', {})
        if gap:
            print("\n🔬 4. DIAGNÓSTICO DE GENERALIZAÇÃO (TREINO vs TESTE):")
            print(f"   - Acurácia Treino: {gap['train_accuracy'] * 100:.2f}% | Teste: {gap['test_accuracy'] * 100:.2f}% | Gap: {gap['accuracy_gap'] * 100:+.2f}%")
            print(f"   - F1-Score Treino: {gap['train_f1']:.4f} | Teste: {gap['test_f1']:.4f} | Gap: {gap['f1_gap']:+.4f}")
            if gap['accuracy_gap'] > 0.15:
                print("   ⚠️ Alerta: Gap elevado entre treino e teste (>15%), indicando leve sobreajuste (overfitting).")
            else:
                print("   ✅ Bom equilíbrio de generalização entre treino e teste.")

        # 5. Matriz de Confusão e Taxas de Erro
        cm = metrics['confusion_matrix']
        print("\n🔢 5. MATRIZ DE CONFUSÃO & DIAGNÓSTICO DE ERROS:")
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"   ┌───────────────┬─────────────────────────┬─────────────────────────┐")
            print(f"   │               │ Predito: FATO (0)       │ Predito: FAKE (1)       │")
            print(f"   ├───────────────┼─────────────────────────┼─────────────────────────┤")
            print(f"   │ Real: FATO (0)│ Verdadeiro Neg (TN): {tn:<4}│ Falso Positivo (FP): {fp:<4}│")
            print(f"   │ Real: FAKE (1)│ Falso Negativo (FN): {fn:<4}│ Verdadeiro Pos (TP): {tp:<4}│")
            print(f"   └───────────────┴─────────────────────────┴─────────────────────────┘")
            if metrics['fpr'] is not None:
                print(f"   - Taxa de Falso Positivo (FPR / Falso Alarme): {metrics['fpr'] * 100:.2f}%")
            if metrics['fnr'] is not None:
                print(f"   - Taxa de Falso Negativo (FNR / Fake Oculta): {metrics['fnr'] * 100:.2f}%")
        else:
            print(cm)

        # 6. Relatório por Classe
        print("\n📋 6. RELATÓRIO DETALHADO POR CLASSE (Scikit-Learn Classification Report):")
        print(metrics['classification_report_text'])

        # 7. Eficiência Computacional
        eff = metrics.get('efficiency', {})
        print("⚡ 7. DESEMPENHO E LATÊNCIA:")
        print(f"   ⏱️ Tempo de Treinamento:                  {eff.get('training_time_seconds', 0.0):.4f}s")
        print(f"   ⚡ Latência Média de Inferência:          {eff.get('latency_ms_per_sample', 0.0):.3f} ms / amostra")
        print(f"   🚀 Throughput de Inferência:              {eff.get('throughput_samples_per_sec', 0.0):.1f} amostras/s")
        print("=" * 70)

    def evaluate_cross_validation(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> dict:
        """
        Executa validação cruzada estratificada K-Fold e retorna médias e desvios padrão de múltiplas métricas.
        """
        unique_classes, class_counts = np.unique(y, return_counts=True)
        if len(unique_classes) < 2 or np.min(class_counts) < 2:
            print("⚠️ Amostras insuficientes por classe para validação cruzada.")
            return {}

        effective_cv = min(cv, int(np.min(class_counts)))
        if effective_cv < 2:
            return {}

        print(f"\n🔄 Executando Validação Cruzada Estratificada ({effective_cv}-Folds)...")
        skf = StratifiedKFold(n_splits=effective_cv, shuffle=True, random_state=42)
        
        scoring = {
            'accuracy': 'accuracy',
            'balanced_accuracy': 'balanced_accuracy',
            'precision_weighted': 'precision_weighted',
            'recall_weighted': 'recall_weighted',
            'f1_weighted': 'f1_weighted',
            'f1_macro': 'f1_macro',
        }
        
        # Se for binário, adiciona ROC-AUC
        if len(np.unique(y)) == 2:
            scoring['roc_auc'] = 'roc_auc'

        X_processed = self.scaler.fit_transform(X) if self.scaler is not None else X
<<<<<<< HEAD
        scores = cross_validate(self.mlp, X_processed, y, cv=skf, scoring=scoring, n_jobs=-1, error_score='raise')
=======
        scores = cross_validate(self.mlp, X_processed, y, cv=skf, scoring=scoring, n_jobs=-1, error_score=np.nan)
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)

        cv_summary = {}
        print("\n📋 RESULTADOS DA VALIDAÇÃO CRUZADA (Média ± Desvio Padrão):")
        for key in scoring.keys():
            test_key = f'test_{key}'
            if test_key in scores:
                mean_val = np.mean(scores[test_key])
                std_val = np.std(scores[test_key])
                cv_summary[key] = {'mean': mean_val, 'std': std_val, 'scores': scores[test_key].tolist()}
                print(f"   🔹 {key.replace('_', ' ').capitalize():<24}: {mean_val:.4f} (±{std_val:.4f})")

        return cv_summary

    def save_learning_plots(self, metrics: dict, output_dir: str = "outputs/plots", y_test: np.ndarray = None, y_proba: np.ndarray = None) -> list:
        """
        Gera e salva gráficos detalhados de aprendizado e avaliação em uma pasta específica:
        1. Curva de Perda (Loss Curve) e Validação ao longo das épocas
        2. Matriz de Confusão Visual (Heatmap)
        3. Gráfico de Barras com Todas as Métricas
        4. Curvas ROC e Precision-Recall (quando aplicável)
        5. Dashboard Completo Integrado (4 painéis em 1 imagem de alta resolução)
        """
        import os
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, precision_recall_curve

        os.makedirs(output_dir, exist_ok=True)
        saved_files = []

        # Estilo padrão limpo
        plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 10})

        # ==========================================
        # 1. Gráfico da Curva de Perda (Loss Curve)
        # ==========================================
        loss_curve = metrics.get('learning_dynamics', {}).get('loss_curve', [])
        val_scores = metrics.get('learning_dynamics', {}).get('validation_scores', [])

        if loss_curve and len(loss_curve) > 0:
            fig, ax1 = plt.subplots(figsize=(8, 5))
            epochs = range(1, len(loss_curve) + 1)

            color = '#1f77b4'
            ax1.set_xlabel('Época / Iteração', fontweight='bold')
            ax1.set_ylabel('Loss de Treinamento (Cross-Entropy)', color=color, fontweight='bold')
            line1 = ax1.plot(epochs, loss_curve, color=color, linewidth=2.2, label='Loss Treino', marker='o', markersize=3)
            ax1.tick_params(axis='y', labelcolor=color)
            ax1.grid(True, linestyle='--', alpha=0.6)

            lines = line1
            labels_legend = [l.get_label() for l in lines]

            if val_scores and len(val_scores) > 0:
                ax2 = ax1.twinx()
                color_val = '#ff7f0e'
                ax2.set_ylabel('Score de Validação Interna', color=color_val, fontweight='bold')
                val_epochs = range(1, len(val_scores) + 1)
                line2 = ax2.plot(val_epochs, val_scores, color=color_val, linewidth=2.0, linestyle='--', label='Acurácia Validação', marker='s', markersize=3)
                ax2.tick_params(axis='y', labelcolor=color_val)
                lines = line1 + line2
                labels_legend = [l.get_label() for l in lines]

            ax1.legend(lines, labels_legend, loc='best', framealpha=0.9)
            plt.title('Curva de Aprendizado da MLP (Convergência de Perda)', fontsize=12, fontweight='bold', pad=12)
            plt.tight_layout()
            
            loss_file = os.path.join(output_dir, 'learning_loss_curve.png')
            plt.savefig(loss_file, dpi=300)
            plt.close(fig)
            saved_files.append(loss_file)

        # ==========================================
        # 2. Matriz de Confusão Visual (Heatmap)
        # ==========================================
        cm = metrics.get('confusion_matrix', None)
        if cm is not None:
            fig, ax = plt.subplots(figsize=(6, 5))
            cax = ax.matshow(cm, cmap='Blues', alpha=0.85)
            fig.colorbar(cax)

            class_labels = ['Fato (0)', 'Fake (1)'] if cm.shape == (2, 2) else [f'Classe {i}' for i in range(cm.shape[0])]
            ax.set_xticks(range(len(class_labels)))
            ax.set_yticks(range(len(class_labels)))
            ax.set_xticklabels(class_labels, fontweight='bold')
            ax.set_yticklabels(class_labels, fontweight='bold')

            # Preenchimento numérico e percentual
            total_samples = np.sum(cm)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    val = cm[i, j]
                    pct = (val / total_samples * 100) if total_samples > 0 else 0
                    text_color = "white" if val > (cm.max() / 2) else "black"
                    ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=text_color, fontweight='bold', fontsize=11)

            plt.title('Matriz de Confusão (Predito vs Real)', fontsize=12, fontweight='bold', pad=16)
            plt.xlabel('Predição do Modelo', fontweight='bold', labelpad=8)
            plt.ylabel('Classe Real (Gabarito)', fontweight='bold', labelpad=8)
            plt.tight_layout()

            cm_file = os.path.join(output_dir, 'confusion_matrix.png')
            plt.savefig(cm_file, dpi=300)
            plt.close(fig)
            saved_files.append(cm_file)

        # ==========================================
        # 3. Gráfico de Barras de Métricas Gerais
        # ==========================================
        metric_names = []
        metric_values = []
        colors = []

        plot_candidates = [
            ('Acurácia Global', metrics.get('accuracy'), '#2ca02c'),
            ('Acurácia Balanceada', metrics.get('balanced_accuracy'), '#34bf49'),
            ('F1-Score (Weighted)', metrics.get('f1_score_weighted'), '#1f77b4'),
            ('F1-Score (Macro)', metrics.get('f1_score_macro'), '#17becf'),
            ('Precisão (Weighted)', metrics.get('precision_weighted'), '#9467bd'),
            ('Recall (Weighted)', metrics.get('recall_weighted'), '#8c564b'),
            ('Especificidade', metrics.get('specificity'), '#e377c2'),
            ('ROC-AUC Score', metrics.get('roc_auc'), '#ff7f0e'),
            ('PR-AUC (Avg Precision)', metrics.get('pr_auc_avg_precision'), '#bcbd22'),
            ('Matthews Corr (MCC)', metrics.get('mcc'), '#7f7f7f'),
        ]

        for name, val, col in plot_candidates:
            if val is not None:
                metric_names.append(name)
                metric_values.append(val * 100 if val <= 1.0 and val >= -1.0 else val)
                colors.append(col)

        if metric_names:
            fig, ax = plt.subplots(figsize=(9, 6))
            bars = ax.barh(metric_names[::-1], metric_values[::-1], color=colors[::-1], edgecolor='black', height=0.65)
            ax.set_xlim(-10, 110)
            ax.set_xlabel('Desempenho (%) / Score', fontweight='bold')
            ax.set_title('Resumo Geral de Desempenho e Métricas de Aprendizado', fontsize=12, fontweight='bold')
            ax.grid(axis='x', linestyle='--', alpha=0.6)

            for bar in bars:
                width = bar.get_width()
                label_x = width + 1.5 if width >= 0 else width - 6.0
                ax.text(label_x, bar.get_y() + bar.get_height() / 2, f"{width:.2f}%" if width >= 0 else f"{width:.2f}",
                        va='center', ha='left' if width >= 0 else 'right', fontweight='bold', fontsize=9)

            plt.tight_layout()
            bar_file = os.path.join(output_dir, 'metrics_summary_barchart.png')
            plt.savefig(bar_file, dpi=300)
            plt.close(fig)
            saved_files.append(bar_file)

        # ==========================================
        # 4. Curvas ROC e Precision-Recall
        # ==========================================
        if y_test is not None and y_proba is not None and len(np.unique(y_test)) == 2:
            try:
                y_scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                fpr_vals, tpr_vals, _ = roc_curve(y_test, y_scores)
                prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_scores)
                roc_val = metrics.get('roc_auc', 0.0)
                pr_val = metrics.get('pr_auc_avg_precision', 0.0)

                fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

                # ROC
                ax_roc.plot(fpr_vals, tpr_vals, color='#1f77b4', linewidth=2.2, label=f'MLP (AUC = {roc_val:.3f})')
                ax_roc.plot([0, 1], [0, 1], color='grey', linestyle='--', label='Aleatório (AUC = 0.50)')
                ax_roc.set_xlabel('Taxa de Falso Positivo (FPR)', fontweight='bold')
                ax_roc.set_ylabel('Taxa de Verdadeiro Positivo (TPR / Recall)', fontweight='bold')
                ax_roc.set_title('Curva ROC (Receiver Operating Characteristic)', fontweight='bold')
                ax_roc.legend(loc='lower right')
                ax_roc.grid(True, linestyle='--', alpha=0.6)

                # Precision-Recall
                ax_pr.plot(rec_vals, prec_vals, color='#2ca02c', linewidth=2.2, label=f'MLP (AP = {pr_val:.3f})')
                baseline = np.mean(y_test)
                ax_pr.axhline(baseline, color='grey', linestyle='--', label=f'Baseline ({baseline:.2f})')
                ax_pr.set_xlabel('Recall (Sensibilidade)', fontweight='bold')
                ax_pr.set_ylabel('Precisão', fontweight='bold')
                ax_pr.set_title('Curva Precision-Recall', fontweight='bold')
                ax_pr.legend(loc='lower left')
                ax_pr.grid(True, linestyle='--', alpha=0.6)

                plt.tight_layout()
                curves_file = os.path.join(output_dir, 'roc_and_pr_curves.png')
                plt.savefig(curves_file, dpi=300)
                plt.close(fig)
                saved_files.append(curves_file)
            except Exception:
                pass

        # ==========================================
        # 5. Dashboard Completo Integrado (Multi-Painel)
        # ==========================================
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('DASHBOARD COMPLETO DE APRENDIZADO E AVALIAÇÃO - FAKE NEWS DETECTOR', fontsize=14, fontweight='bold', y=0.98)

        # Painel 1: Curva de Perda
        if loss_curve and len(loss_curve) > 0:
            axs[0, 0].plot(range(1, len(loss_curve) + 1), loss_curve, color='#1f77b4', linewidth=2.0, marker='o', markersize=3, label='Loss Treino')
            axs[0, 0].set_title('1. Curva de Perda (Loss Convergence)', fontweight='bold')
            axs[0, 0].set_xlabel('Iterações / Épocas')
            axs[0, 0].set_ylabel('Loss')
            axs[0, 0].grid(True, linestyle='--', alpha=0.6)
            axs[0, 0].legend()
        else:
            axs[0, 0].text(0.5, 0.5, 'Dados de perda não disponíveis', ha='center', va='center')

        # Painel 2: Matriz de Confusão
        if cm is not None:
            cax = axs[0, 1].matshow(cm, cmap='Blues', alpha=0.85)
            class_labels = ['Fato (0)', 'Fake (1)'] if cm.shape == (2, 2) else [f'C{i}' for i in range(cm.shape[0])]
            axs[0, 1].set_xticks(range(len(class_labels)))
            axs[0, 1].set_yticks(range(len(class_labels)))
            axs[0, 1].set_xticklabels(class_labels, fontweight='bold')
            axs[0, 1].set_yticklabels(class_labels, fontweight='bold')
            total_samples = np.sum(cm)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    val = cm[i, j]
                    pct = (val / total_samples * 100) if total_samples > 0 else 0
                    axs[0, 1].text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center",
                                  color="white" if val > (cm.max() / 2) else "black", fontweight='bold')
            axs[0, 1].set_title('2. Matriz de Confusão', fontweight='bold', pad=12)
            axs[0, 1].set_xlabel('Predição do Modelo')
            axs[0, 1].set_ylabel('Classe Real')

        # Painel 3: Métricas
        if metric_names:
            bars = axs[1, 0].barh(metric_names[::-1], metric_values[::-1], color=colors[::-1], edgecolor='black', height=0.6)
            axs[1, 0].set_xlim(-10, 110)
            axs[1, 0].set_title('3. Métricas de Classificação (%)', fontweight='bold')
            axs[1, 0].set_xlabel('Score (%)')
            axs[1, 0].grid(axis='x', linestyle='--', alpha=0.6)
            for bar in bars:
                w = bar.get_width()
                axs[1, 0].text(w + 1.5 if w >= 0 else w - 6.0, bar.get_y() + bar.get_height()/2,
                               f"{w:.1f}%" if w >= 0 else f"{w:.1f}", va='center', fontsize=8, fontweight='bold')

        # Painel 4: Diagnóstico de Generalização & Treino vs Teste
        gap = metrics.get('generalization_gap', {})
        if gap:
            cat = ['Acurácia', 'F1-Score']
            train_vals = [gap['train_accuracy'] * 100, gap['train_f1'] * 100]
            test_vals = [gap['test_accuracy'] * 100, gap['test_f1'] * 100]
            x_pos = np.arange(len(cat))
            width = 0.35
            axs[1, 1].bar(x_pos - width/2, train_vals, width, label='Treino', color='#1f77b4', edgecolor='black')
            axs[1, 1].bar(x_pos + width/2, test_vals, width, label='Teste', color='#ff7f0e', edgecolor='black')
            axs[1, 1].set_xticks(x_pos)
            axs[1, 1].set_xticklabels(cat, fontweight='bold')
            axs[1, 1].set_ylim(0, 115)
            axs[1, 1].set_ylabel('Desempenho (%)', fontweight='bold')
            axs[1, 1].set_title('4. Diagnóstico de Generalização (Treino vs Teste)', fontweight='bold')
            axs[1, 1].legend()
            axs[1, 1].grid(axis='y', linestyle='--', alpha=0.6)
            for i in range(len(cat)):
                axs[1, 1].text(x_pos[i] - width/2, train_vals[i] + 2, f"{train_vals[i]:.1f}%", ha='center', fontweight='bold', fontsize=9)
                axs[1, 1].text(x_pos[i] + width/2, test_vals[i] + 2, f"{test_vals[i]:.1f}%", ha='center', fontweight='bold', fontsize=9)
        else:
            axs[1, 1].text(0.5, 0.5, 'Comparativo treino vs teste', ha='center', va='center')

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        dash_file = os.path.join(output_dir, 'full_evaluation_dashboard.png')
        plt.savefig(dash_file, dpi=300)
        plt.close(fig)
        saved_files.append(dash_file)

        print(f"\n🖼️ Gráficos de aprendizagem gerados e salvos com sucesso em:\n   📁 {os.path.abspath(output_dir)}")
        for f in saved_files:
            print(f"   ✅ {os.path.basename(f)}")

        return saved_files

    def train_and_evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        run_cv: bool = False,
        cv_folds: int = 5,
        save_plots: bool = True,
        plots_dir: str = "outputs/plots"
    ):
        """
        Divide os dados em treino/teste, treina a MLP, imprime relatório de métricas e salva gráficos de aprendizagem.
        """
        unique_classes, class_counts = np.unique(y, return_counts=True)
        can_stratify = len(unique_classes) > 1 and np.min(class_counts) >= 2

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if can_stratify else None
        )

        print(f"\n🧠 Treinando MLP...")
        print(f"   - Dimensão total das features: {X.shape[1]}")
        print(f"   - Amostras de Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")
        print(f"   - Arquitetura das camadas ocultas: {self.mlp.hidden_layer_sizes}")

        # Treina com os dados de treino
        self.fit(X_train, y_train)

        # Computa métricas detalhadas
        metrics = self.compute_detailed_metrics(X_test, y_test, X_train=X_train, y_train=y_train)

        # Exibe o dashboard formatado
        self.print_metrics_dashboard(metrics)

        # Validação Cruzada se solicitado
        if run_cv and len(np.unique(y)) > 1 and len(y) >= cv_folds * 2:
            cv_results = self.evaluate_cross_validation(X, y, cv=cv_folds)
            metrics['cross_validation'] = cv_results

        # Gerar e salvar gráficos
        if save_plots:
            y_proba = None
            try:
                X_test_scaled = self.scaler.transform(X_test) if self.scaler is not None else X_test
                y_proba = self.mlp.predict_proba(X_test_scaled)
            except Exception:
                pass
            saved_plots = self.save_learning_plots(metrics, output_dir=plots_dir, y_test=y_test, y_proba=y_proba)
            metrics['saved_plots'] = saved_plots

        metrics['model'] = self.mlp
        return metrics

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


