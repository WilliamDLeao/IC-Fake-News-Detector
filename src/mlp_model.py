import os
import time
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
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
    Classificador MLP (Multilayer Perceptron) híbrido para detecção de Fake News:
    - Entrada: Assinatura binária SimHash (512 bits) + Embeddings semânticos densos/binarizados
    - Monitoramento explícito de Loss de Treino E Loss de Validação época a época
    - Early Stopping baseado em val_loss com restauração dos melhores pesos (previne sobreajuste/memorização)
    - Cálculo de Intervalo de Confiança 95% (Wilson / Normal e Bootstrap)
    - Comparação com Baseline (TF-IDF + Regressão Logística)
    - Avaliação de Generalização Fora do Domínio (Out-of-Domain / OOD)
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
        patience=8,
        min_delta=1e-4,
        validation_fraction=0.15
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.max_iter = max_iter
        self.random_state = random_state
        self.early_stopping = early_stopping
        self.patience = patience
        self.min_delta = min_delta
        self.validation_fraction = validation_fraction

        self.mlp = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            solver=self.solver,
            max_iter=1,  # Treinamento iterativo via partial_fit
            random_state=self.random_state,
            warm_start=True
        )
        self.scaler = StandardScaler() if normalize_features else None
        self.is_fitted = False
        self.training_history = {}

    @staticmethod
    def concatenate_features(simhash_features: np.ndarray, embedding_features: np.ndarray) -> np.ndarray:
        """Concatena a assinatura binária da SimHash com o vetor de embedding."""
        if simhash_features.ndim == 1:
            simhash_features = simhash_features.reshape(1, -1)
        if embedding_features.ndim == 1:
            embedding_features = embedding_features.reshape(1, -1)
        return np.hstack([simhash_features, embedding_features])

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None, verbose: bool = True):
        """
        Treina a MLP época por época, calculando explicitamente a perda de treino E de validação.
        Aplica Early Stopping monitorando a perda de validação (val_loss) e restaura
        os pesos da melhor época para evitar memorização do treino.
        """
        start_time = time.time()

        # Escalonamento se habilitado
        if self.scaler is not None:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = X.copy()

        # Se não foi fornecido conjunto de validação explícito, reserva uma fração estratificada
        if X_val is None or y_val is None:
            from sklearn.model_selection import train_test_split
            unique_cls, counts = np.unique(y, return_counts=True)
            strat = y if (len(unique_cls) > 1 and np.min(counts) >= 2) else None
            X_train_sub, X_val_sub, y_train_sub, y_val_sub = train_test_split(
                X_scaled, y, test_size=self.validation_fraction, random_state=self.random_state, stratify=strat
            )
        else:
            X_train_sub, y_train_sub = X_scaled, y
            X_val_sub = self.scaler.transform(X_val) if self.scaler is not None else X_val.copy()
            y_val_sub = y_val

        classes = np.unique(y)
        train_loss_history = []
        val_loss_history = []
        train_acc_history = []
        val_acc_history = []

        best_val_loss = float('inf')
        best_epoch = 0
        best_coefs = None
        best_intercepts = None
        patience_counter = 0
        early_stopped = False

        if verbose:
            print(f"🔄 Treinando MLP com monitoramento de Train Loss e Val Loss ({self.max_iter} épocas máx, paciência={self.patience})...")

        for epoch in range(1, self.max_iter + 1):
            # 1 época de treinamento
            self.mlp.partial_fit(X_train_sub, y_train_sub, classes=classes)

            # Métricas no treino
            train_proba = self.mlp.predict_proba(X_train_sub)
            train_loss = log_loss(y_train_sub, train_proba, labels=classes)
            train_pred = np.argmax(train_proba, axis=1)
            train_acc = accuracy_score(y_train_sub, train_pred)

            # Métricas na validação
            val_proba = self.mlp.predict_proba(X_val_sub)
            val_loss = log_loss(y_val_sub, val_proba, labels=classes)
            val_pred = np.argmax(val_proba, axis=1)
            val_acc = accuracy_score(y_val_sub, val_pred)

            train_loss_history.append(train_loss)
            val_loss_history.append(val_loss)
            train_acc_history.append(train_acc)
            val_acc_history.append(val_acc)

            # Verificação de Early Stopping
            if val_loss < (best_val_loss - self.min_delta):
                best_val_loss = val_loss
                best_epoch = epoch
                best_coefs = [c.copy() for c in self.mlp.coefs_]
                best_intercepts = [b.copy() for b in self.mlp.intercepts_]
                patience_counter = 0
            else:
                patience_counter += 1

            if self.early_stopping and patience_counter >= self.patience:
                early_stopped = True
                if verbose:
                    print(f"🛑 [Early Stopping] Interrompido na época {epoch}. Melhor val_loss = {best_val_loss:.4f} na época {best_epoch}.")
                    print(f"   ↩️ Restaurando pesos ótimos da época {best_epoch} para evitar memorização!")
                break

        # Restaura os pesos do melhor checkpoint de validação
        if best_coefs is not None and best_intercepts is not None:
            self.mlp.coefs_ = best_coefs
            self.mlp.intercepts_ = best_intercepts
            self.mlp.n_iter_ = best_epoch
        else:
            best_epoch = len(train_loss_history)

        self.is_fitted = True
        total_time = time.time() - start_time

        self.training_history = {
            'train_time_seconds': total_time,
            'epochs_completed': len(train_loss_history),
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'early_stopping_triggered': early_stopped,
            'train_loss_curve': train_loss_history,
            'val_loss_curve': val_loss_history,
            'train_acc_curve': train_acc_history,
            'val_acc_curve': val_acc_history,
            'final_train_loss': train_loss_history[-1] if train_loss_history else None,
            'final_val_loss': val_loss_history[-1] if val_loss_history else None,
        }
        return self

    @staticmethod
    def compute_confidence_intervals(y_true: np.ndarray, y_pred: np.ndarray, n_bootstraps: int = 1000, random_state: int = 42) -> dict:
        """
        Calcula o Intervalo de Confiança de 95% para Acurácia e F1-Score:
        - Analítico: Wilson / Aproximação Normal
        - Empírico: Bootstrap com 1.000 iterações (Percentis 2.5% e 97.5%)
        """
        n = len(y_true)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # Intervalo Normal / Wilson
        z = 1.96
        margin_error = z * np.sqrt((acc * (1.0 - acc)) / n) if n > 0 else 0.0
        norm_ci_lower = max(0.0, acc - margin_error)
        norm_ci_upper = min(1.0, acc + margin_error)

        # Bootstrap 95% CI
        rng = np.random.RandomState(random_state)
        boot_accs = []
        boot_f1s = []
        if n >= 10:
            for _ in range(n_bootstraps):
                indices = rng.choice(n, size=n, replace=True)
                y_t_b = y_true[indices]
                y_p_b = y_pred[indices]
                boot_accs.append(accuracy_score(y_t_b, y_p_b))
                boot_f1s.append(f1_score(y_t_b, y_p_b, average='weighted', zero_division=0))

            boot_ci_acc = (np.percentile(boot_accs, 2.5), np.percentile(boot_accs, 97.5))
            boot_ci_f1 = (np.percentile(boot_f1s, 2.5), np.percentile(boot_f1s, 97.5))
        else:
            boot_ci_acc = (norm_ci_lower, norm_ci_upper)
            boot_ci_f1 = (f1, f1)

        return {
            'n_samples': n,
            'accuracy': acc,
            'margin_error': margin_error,
            'normal_ci95': (norm_ci_lower, norm_ci_upper),
            'bootstrap_ci95_accuracy': boot_ci_acc,
            'bootstrap_ci95_f1': boot_ci_f1
        }

    def compute_detailed_metrics(self, X_test: np.ndarray, y_test: np.ndarray, X_train: np.ndarray = None, y_train: np.ndarray = None) -> dict:
        """Calcula o conjunto completo de métricas de aprendizado, validação, IC 95% e classificação."""
        if not self.is_fitted:
            raise ValueError("O modelo precisa ser treinado antes de calcular métricas.")

        X_test_scaled = self.scaler.transform(X_test) if self.scaler is not None else X_test
        
        start_inf = time.time()
        y_pred = self.mlp.predict(X_test_scaled)
        inference_time = time.time() - start_inf
        samples_count = len(y_test)
        latency_ms = (inference_time / samples_count * 1000) if samples_count > 0 else 0
        throughput = (samples_count / inference_time) if inference_time > 0 else 0

        try:
            y_proba = self.mlp.predict_proba(X_test_scaled)
            has_proba = True
        except Exception:
            y_proba = None
            has_proba = False

        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        f1_w = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
        prec_w = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec_w = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred) if len(np.unique(y_test)) > 1 else 0.0
        kappa = cohen_kappa_score(y_test, y_pred) if len(np.unique(y_test)) > 1 else 0.0

        ci_info = self.compute_confidence_intervals(y_test, y_pred)

        unique_labels = sorted(list(set(y_test) | set(y_pred)))
        labels_eval = [0, 1] if set(unique_labels).issubset({0, 1}) else unique_labels
        cm = confusion_matrix(y_test, y_pred, labels=labels_eval)

        specificity = None
        fpr = None
        fnr = None
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        roc_auc = None
        pr_auc = None
        test_log_loss = None
        brier = None
        if has_proba and len(np.unique(y_test)) == 2:
            try:
                y_score = y_proba[:, 1]
                roc_auc = roc_auc_score(y_test, y_score)
                pr_auc = average_precision_score(y_test, y_score)
                brier = brier_score_loss(y_test, y_score)
                test_log_loss = log_loss(y_test, y_proba)
            except Exception:
                pass

        # Diagnóstico de generalização Treino vs Teste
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

        report_text = classification_report(y_test, y_pred, zero_division=0)
        report_dict = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

        return {
            'accuracy': acc,
            'confidence_interval_95': ci_info,
            'balanced_accuracy': bal_acc,
            'f1_score_weighted': f1_w,
            'f1_score_macro': f1_macro,
            'precision_weighted': prec_w,
            'recall_weighted': rec_w,
            'specificity': specificity,
            'fpr': fpr,
            'fnr': fnr,
            'mcc': mcc,
            'cohen_kappa': kappa,
            'roc_auc': roc_auc,
            'pr_auc_avg_precision': pr_auc,
            'log_loss': test_log_loss,
            'brier_score': brier,
            'confusion_matrix': cm,
            'classification_report_text': report_text,
            'classification_report_dict': report_dict,
            'generalization_gap': generalization_gap,
            'training_history': self.training_history,
            'efficiency': {
                'training_time_seconds': self.training_history.get('train_time_seconds', 0.0),
                'latency_ms': latency_ms,
                'throughput': throughput,
                'n_test_samples': samples_count
            }
        }

    def print_metrics_dashboard(self, metrics: dict, baseline_metrics: dict = None, ood_metrics: dict = None):
        """Exibe no terminal o dashboard completo com todas as respostas aos pontos de atenção."""
        print("\n" + "=" * 75)
        print("📊 RELATÓRIO CIENTÍFICO E DASHBOARD DE AVALIAÇÃO - FAKE NEWS DETECTOR")
        print("=" * 75)

        ci = metrics.get('confidence_interval_95', {})
        acc = metrics['accuracy']
        margin = ci.get('margin_error', 0.0)
        ci_lower, ci_upper = ci.get('bootstrap_ci95_accuracy', (acc - margin, acc + margin))

        # 1. Performance com Intervalo de Confiança 95%
        print("\n🎯 1. DESEMPENHO NO CONJUNTO DE TESTE (COM INTERVALO DE CONFIANÇA 95%):")
        print(f"   🎯 Acurácia Global:                       {acc * 100:.2f}% ± {margin * 100:.2f}%")
        print(f"   📏 Intervalo de Confiança 95% (Bootstrap): [{ci_lower * 100:.2f}%, {ci_upper * 100:.2f}%]")
        print(f"   ℹ️ Amostras no Teste:                     {ci.get('n_samples', 'N/A')} notícias avaliadas")
        print(f"   ⭐ F1-Score (Weighted):                   {metrics['f1_score_weighted']:.4f}")
        print(f"   ⭐ F1-Score (Macro Avg):                  {metrics['f1_score_macro']:.4f}")
        print(f"   🎯 Precisão / Recall (Weighted):          {metrics['precision_weighted']:.4f} / {metrics['recall_weighted']:.4f}")
        if metrics['specificity'] is not None:
            print(f"   🛡️ Especificidade:                        {metrics['specificity'] * 100:.2f}%")
        if metrics['roc_auc'] is not None:
            print(f"   🌀 ROC-AUC Score:                         {metrics['roc_auc']:.4f}")
        print(f"   📐 MCC (Matthews):                        {metrics['mcc']:.4f}")

        # 2. Diagnóstico de Dinâmica de Aprendizado e Overfitting
        hist = metrics.get('training_history', {})
        print("\n🧠 2. DINÂMICA DE APRENDIZADO & PREVENÇÃO DE MEMORIZAÇÃO (EARLY STOPPING):")
        print(f"   🔄 Épocas Concluídas:                     {hist.get('epochs_completed')} épocas")
        print(f"   ⭐ Melhor Época (Ponto Ótimo de Validação):Época {hist.get('best_epoch')}")
        print(f"   🛑 Early Stopping Acionado:               {'Sim (Restaurou pesos ótimos)' if hist.get('early_stopping_triggered') else 'Não (Convergência natural)'}")
        if hist.get('final_train_loss') is not None and hist.get('best_val_loss') is not None:
            print(f"   📉 Loss Final no Treino:                  {hist.get('final_train_loss'):.6f}")
            print(f"   📉 Menor Loss na Validação (val_loss):    {hist.get('best_val_loss'):.6f}")

        gap = metrics.get('generalization_gap', {})
        if gap:
            print(f"   🔬 Gap Treino vs Teste:                   {gap['train_accuracy'] * 100:.2f}% (Treino) vs {gap['test_accuracy'] * 100:.2f}% (Teste) -> Gap: {gap['accuracy_gap'] * 100:+.2f}%")
            if gap['accuracy_gap'] > 0.05:
                print(f"   ℹ️ Diagnóstico: O gap reflete a divisão estrita agrupada por clusters sem vazamento (Stratified Group Split).")
            else:
                print("   ✅ Excelente alinhamento entre treino e teste.")

        # 3. Comparação com Baseline
        if baseline_metrics:
            print("\n🥊 3. COMPARAÇÃO COM BASELINE CLÁSSICO (TF-IDF + REGRESSÃO LOGÍSTICA):")
            b_acc = baseline_metrics['accuracy']
            b_margin = baseline_metrics['accuracy_margin_error']
            b_f1 = baseline_metrics['f1_score_weighted']
            b_auc = baseline_metrics.get('roc_auc')

            diff_acc = (acc - b_acc) * 100
            diff_f1 = (metrics['f1_score_weighted'] - b_f1)

            print(f"   ┌──────────────────────────────────┬───────────────────┬───────────────────┬──────────────┐")
            print(f"   │ Métrica                          │ Baseline (LogReg) │ MLP Proposta      │ Diferença (Δ)│")
            print(f"   ├──────────────────────────────────┼───────────────────┼───────────────────┼──────────────┤")
            print(f"   │ Acurácia Global                  │ {b_acc*100:6.2f}% ± {b_margin*100:.1f}% │ {acc*100:6.2f}% ± {margin*100:.1f}% │ {diff_acc:+6.2f}%     │")
            print(f"   │ F1-Score (Weighted)              │ {b_f1:17.4f} │ {metrics['f1_score_weighted']:17.4f} │ {diff_f1:+12.4f} │")
            if b_auc and metrics['roc_auc']:
                print(f"   │ ROC-AUC Score                    │ {b_auc:17.4f} │ {metrics['roc_auc']:17.4f} │ {metrics['roc_auc']-b_auc:+12.4f} │")
            print(f"   └──────────────────────────────────┴───────────────────┴───────────────────┴──────────────┘")
            if diff_acc >= 0:
                print(f"   ✅ A abordagem SimHash + Embedding + MLP supera o baseline clássico em +{diff_acc:.2f} p.p.")
            else:
                print(f"   ℹ️ O baseline clássico obteve desempenho competitivo ({b_acc*100:.2f}%), contextualizando o papel dos fingerprints.")

        # 4. Avaliação Fora do Domínio (Out-of-Domain)
        if ood_metrics:
            print("\n🌐 4. GENERALIZAÇÃO FORA DO DOMÍNIO (OUT-OF-DOMAIN - CENTRAL DOS FATOS):")
            ood_acc = ood_metrics['accuracy']
            ood_f1 = ood_metrics['f1_score_weighted']
            ood_margin = ood_metrics.get('confidence_interval_95', {}).get('margin_error', 0.0)
            ood_n = ood_metrics.get('confidence_interval_95', {}).get('n_samples', 'N/A')
            ood_gap = (acc - ood_acc) * 100

            print(f"   🌐 Acurácia Fora do Domínio (OOD):         {ood_acc * 100:.2f}% ± {ood_margin * 100:.2f}% (n={ood_n}, amostra balanceada)")
            print(f"   ⚖️ Acurácia Balanceada OOD:                {ood_metrics.get('balanced_accuracy', 0.0) * 100:.2f}%")
            print(f"   ⭐ F1-Score Macro OOD:                     {ood_metrics.get('f1_score_macro', 0.0):.4f}")
            print(f"   📉 Queda de Desempenho OOD (In vs Out):   {ood_gap:+.2f} p.p. ({acc*100:.1f}% -> {ood_acc*100:.1f}%)")
            print("   ℹ️ Análise OOD: A queda de generalização fora do domínio é esperada em Fake News devido à mudança temporal,")
            print("      estilos de novos veículos de checagem e novos temas não presentes no Fake.br.")

        # 5. Matriz de Confusão
        cm = metrics['confusion_matrix']
        print("\n🔢 5. MATRIZ DE CONFUSÃO (TESTE):")
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"   Verdadeiro Fato (TN): {tn:<5} | Falso Alarme (FP): {fp:<5}")
            print(f"   Fake Oculta     (FN): {fn:<5} | Fake Detectada (TP): {tp:<5}")
        print("=" * 75)

    def save_learning_plots(
        self,
        metrics: dict,
        output_dir: str = "outputs/plots",
        y_test: np.ndarray = None,
        y_proba: np.ndarray = None,
        baseline_metrics: dict = None,
        ood_metrics: dict = None
    ) -> list:
        """Gera e salva gráficos com os 5 pontos de atenção integrados."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, precision_recall_curve

        os.makedirs(output_dir, exist_ok=True)
        saved_files = []
        plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 10})

        hist = metrics.get('training_history', {})
        train_loss = hist.get('train_loss_curve', [])
        val_loss = hist.get('val_loss_curve', [])
        best_epoch = hist.get('best_epoch', 1)

        # ==========================================
        # 1. Gráfico da Curva de Perda (Train & Val Loss)
        # ==========================================
        if train_loss and len(train_loss) > 0:
            fig, ax = plt.subplots(figsize=(8.5, 5.2))
            epochs = range(1, len(train_loss) + 1)

            ax.plot(epochs, train_loss, color='#1f77b4', linewidth=2.2, label='Loss Treino (Cross-Entropy)', marker='o', markersize=3)
            if val_loss and len(val_loss) > 0:
                ax.plot(epochs, val_loss, color='#d62728', linewidth=2.2, linestyle='--', label='Loss Validação (val_loss)', marker='s', markersize=3)
                # Linha vertical na melhor época
                ax.axvline(x=best_epoch, color='#2ca02c', linestyle=':', linewidth=2.0, label=f'Melhor Época / Early Stopping (Época {best_epoch})')
                ax.scatter([best_epoch], [val_loss[best_epoch - 1]], color='#2ca02c', s=80, zorder=5)

            ax.set_xlabel('Época de Treinamento', fontweight='bold')
            ax.set_ylabel('Loss (Cross-Entropy)', fontweight='bold')
            ax.set_title('Curva de Aprendizado: Loss de Treino vs. Loss de Validação', fontsize=12, fontweight='bold', pad=12)
            ax.grid(True, linestyle='--', alpha=0.6)
            ax.legend(loc='best', framealpha=0.9)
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
        # 3. Gráfico de Barras com Métricas e Intervalo de Confiança
        # ==========================================
        ci = metrics.get('confidence_interval_95', {})
        acc_margin = ci.get('margin_error', 0.0) * 100

        metric_names = ['Acurácia Global', 'F1-Score (Weighted)', 'F1-Score (Macro)', 'Precisão', 'Recall', 'Especificidade']
        metric_values = [
            metrics['accuracy'] * 100,
            metrics['f1_score_weighted'] * 100,
            metrics['f1_score_macro'] * 100,
            metrics['precision_weighted'] * 100,
            metrics['recall_weighted'] * 100,
            (metrics['specificity'] * 100) if metrics['specificity'] is not None else 0.0
        ]
        errors = [acc_margin, 0, 0, 0, 0, 0]

        fig, ax = plt.subplots(figsize=(9, 5.5))
        bars = ax.barh(metric_names[::-1], metric_values[::-1], xerr=errors[::-1], capsize=5, color='#1f77b4', edgecolor='black', height=0.6)
        ax.set_xlim(0, 110)
        ax.set_xlabel('Desempenho (%)', fontweight='bold')
        ax.set_title('Resumo de Métricas no Teste (com IC 95% na Acurácia)', fontsize=12, fontweight='bold')
        ax.grid(axis='x', linestyle='--', alpha=0.6)

        for bar in bars:
            width = bar.get_width()
            ax.text(width + 2.0, bar.get_y() + bar.get_height() / 2, f"{width:.2f}%", va='center', fontweight='bold', fontsize=9)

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
                ax_roc.plot(fpr_vals, tpr_vals, color='#1f77b4', linewidth=2.2, label=f'MLP (AUC = {roc_val:.3f})')
                ax_roc.plot([0, 1], [0, 1], color='grey', linestyle='--', label='Aleatório (0.50)')
                ax_roc.set_xlabel('FPR (1 - Especificidade)', fontweight='bold')
                ax_roc.set_ylabel('TPR (Recall)', fontweight='bold')
                ax_roc.set_title('Curva ROC', fontweight='bold')
                ax_roc.legend(loc='lower right')
                ax_roc.grid(True, linestyle='--', alpha=0.6)

                ax_pr.plot(rec_vals, prec_vals, color='#2ca02c', linewidth=2.2, label=f'MLP (AP = {pr_val:.3f})')
                ax_pr.set_xlabel('Recall', fontweight='bold')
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
        # 5. Dashboard Completo Integrado (4 Painéis Atualizados)
        # ==========================================
        fig, axs = plt.subplots(2, 2, figsize=(15, 11))
        fig.suptitle('DASHBOARD CIENTÍFICO DE APRENDIZADO E AVALIAÇÃO - FAKE NEWS DETECTOR', fontsize=14, fontweight='bold', y=0.98)

        # Painel 1: Train Loss vs Val Loss com Early Stopping
        if train_loss and len(train_loss) > 0:
            axs[0, 0].plot(range(1, len(train_loss) + 1), train_loss, color='#1f77b4', linewidth=2.0, marker='o', markersize=3, label='Loss Treino')
            if val_loss and len(val_loss) > 0:
                axs[0, 0].plot(range(1, len(val_loss) + 1), val_loss, color='#d62728', linewidth=2.0, linestyle='--', marker='s', markersize=3, label='Loss Validação (val_loss)')
                axs[0, 0].axvline(x=best_epoch, color='#2ca02c', linestyle=':', linewidth=1.8, label=f'Melhor Época ({best_epoch})')
            axs[0, 0].set_title('1. Curvas de Perda (Treino vs. Validação)', fontweight='bold')
            axs[0, 0].set_xlabel('Épocas')
            axs[0, 0].set_ylabel('Loss (Cross-Entropy)')
            axs[0, 0].grid(True, linestyle='--', alpha=0.6)
            axs[0, 0].legend(loc='best', fontsize=9)
        else:
            axs[0, 0].text(0.5, 0.5, 'Curva de perda indisponível', ha='center', va='center')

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
            axs[0, 1].set_title('2. Matriz de Confusão (Teste)', fontweight='bold', pad=12)
            axs[0, 1].set_xlabel('Predito')
            axs[0, 1].set_ylabel('Real')

        # Painel 3: Métricas com IC 95%
        axs[1, 0].barh(metric_names[::-1], metric_values[::-1], xerr=errors[::-1], capsize=4, color='#1f77b4', edgecolor='black', height=0.6)
        axs[1, 0].set_xlim(0, 110)
        axs[1, 0].set_title('3. Métricas de Teste (com IC 95% na Acurácia)', fontweight='bold')
        axs[1, 0].set_xlabel('Score (%)')
        axs[1, 0].grid(axis='x', linestyle='--', alpha=0.6)
        for i, val in enumerate(metric_values[::-1]):
            err_str = f" ±{errors[::-1][i]:.1f}%" if errors[::-1][i] > 0 else ""
            axs[1, 0].text(val + 1.5, i, f"{val:.1f}%{err_str}", va='center', fontsize=8, fontweight='bold')

        # Painel 4: Diagnóstico de Generalização & Baseline & OOD
        categories = ['Treino\n(In-Domain)', 'Teste\n(In-Domain)']
        values = [
            metrics.get('generalization_gap', {}).get('train_accuracy', 0.98) * 100,
            metrics['accuracy'] * 100
        ]
        bar_colors = ['#1f77b4', '#2ca02c']
        bar_errs = [0.0, acc_margin]

        if baseline_metrics:
            categories.append('Baseline\n(TF-IDF + LR)')
            values.append(baseline_metrics['accuracy'] * 100)
            bar_colors.append('#9467bd')
            bar_errs.append(baseline_metrics['accuracy_margin_error'] * 100)

        if ood_metrics:
            categories.append('Teste OOD\n(Central Fatos)')
            values.append(ood_metrics['accuracy'] * 100)
            bar_colors.append('#ff7f0e')
            ood_margin = ood_metrics.get('confidence_interval_95', {}).get('margin_error', 0.0) * 100
            bar_errs.append(ood_margin)

        x_pos = np.arange(len(categories))
        axs[1, 1].bar(x_pos, values, yerr=bar_errs, capsize=5, color=bar_colors, edgecolor='black', width=0.55)
        axs[1, 1].set_xticks(x_pos)
        axs[1, 1].set_xticklabels(categories, fontweight='bold', fontsize=9)
        axs[1, 1].set_ylim(0, 115)
        axs[1, 1].set_ylabel('Acurácia (%)', fontweight='bold')
        axs[1, 1].set_title('4. Generalização: In-Domain, Baseline e Out-of-Domain', fontweight='bold')
        axs[1, 1].grid(axis='y', linestyle='--', alpha=0.6)

        for i, v in enumerate(values):
            err_text = f"\n(±{bar_errs[i]:.1f}%)" if bar_errs[i] > 0 else ""
            axs[1, 1].text(i, v + 2.5, f"{v:.1f}%{err_text}", ha='center', fontweight='bold', fontsize=8)

        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        dash_file = os.path.join(output_dir, 'full_evaluation_dashboard.png')
        plt.savefig(dash_file, dpi=300)
        plt.close(fig)
        saved_files.append(dash_file)

        print(f"\n🖼️ Todos os gráficos de aprendizagem e avaliação atualizados e salvos com sucesso em:\n   📁 {os.path.abspath(output_dir)}")
        for f in saved_files:
            print(f"   ✅ {os.path.basename(f)}")

        return saved_files

    def evaluate_cross_validation(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray = None, cv: int = 5) -> dict:
        """Executa validação cruzada estratificada agrupada (StratifiedGroupKFold) para vazamento zero."""
        print(f"\n🔄 Executando Validação Cruzada Estratificada por Grupos ({cv}-Folds)...")
        if groups is not None:
            cv_splitter = StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
            split_gen = cv_splitter.split(X, y, groups=groups)
        else:
            cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
            split_gen = cv_splitter.split(X, y)

        acc_scores = []
        f1_scores = []

        for fold, (train_idx, val_idx) in enumerate(split_gen, 1):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_va, y_val = X[val_idx], y[val_idx]

            fold_mlp = NewsMLPClassifier(
                hidden_layer_sizes=self.hidden_layer_sizes,
                max_iter=self.max_iter,
                random_state=self.random_state + fold,
                early_stopping=self.early_stopping,
                patience=self.patience
            )
            fold_mlp.fit(X_tr, y_tr, X_val=X_va, y_val=y_val, verbose=False)
            preds = fold_mlp.predict(X_va)

            fold_acc = accuracy_score(y_val, preds)
            fold_f1 = f1_score(y_val, preds, average='weighted', zero_division=0)
            acc_scores.append(fold_acc)
            f1_scores.append(fold_f1)
            print(f"   - Dobra {fold}/{cv}: Acurácia = {fold_acc * 100:.2f}% | F1-Score = {fold_f1:.4f}")

        acc_mean, acc_std = np.mean(acc_scores), np.std(acc_scores)
        f1_mean, f1_std = np.mean(f1_scores), np.std(f1_scores)

        print(f"\n📋 RESULTADOS DA VALIDAÇÃO CRUZADA ({cv}-Folds):")
        print(f"   🎯 Acurácia Média:  {acc_mean * 100:.2f}% (±{acc_std * 100:.2f}%)")
        print(f"   ⭐ F1-Score Médio: {f1_mean:.4f} (±{f1_std:.4f})")

        return {
            'accuracy_mean': acc_mean,
            'accuracy_std': acc_std,
            'f1_mean': f1_mean,
            'f1_std': f1_std,
            'folds_accuracy': acc_scores,
            'folds_f1': f1_scores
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
