# 📰 Fake News Detector: Fusão SimHash + Embedding + MLP

Sistema avançado de detecção e classificação de notícias falsas (*Fake News*) que combina **assinaturas binárias de similaridade estrutural (SimHash)** e **representações semânticas densas (Embeddings)** através de uma rede neural **Perceptron Multicamadas (MLP)**.

O projeto é adaptado para o idioma português (PT-BR) com suporte prioritário ao benchmark **Fake.br-Corpus (NILC/USP)** organizado nas pastas `data/fake/` e `data/true/` (7.200 notícias alinhadas e balanceadas), mantendo compatibilidade com o dataset **Central dos Fatos** e bases convencionais (`True.csv` / `Fake.csv`).

---

## 🚀 Arquitetura e Fluxo do Sistema

```
                        ┌──────────────────────────────┐
                        │   Texto da Notícia Bruta     │
                        │  (Fake.br-Corpus fake/ true) │
                        └──────────────┬───────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │       NewsNormalizer         │
                        │  (Limpeza PT-BR & Entidades) │
                        └──────────────┬───────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    │                                     │
                    ▼                                     ▼
     ┌─────────────────────────────┐       ┌─────────────────────────────┐
     │    FingerprintGenerator     │       │     EmbeddingGenerator      │
     │   Assinatura SimHash 512b   │       │     Embedding Denso 128d    │
     │      [0.0, 1.0, 1.0, ...]   │       │     [0.34, -0.12, 0.88...]  │
     └──────────────┬──────────────┘       └──────────────┬──────────────┘
                    │                                     │
                    └──────────────────┬──────────────────┘
                                       │ (Concatenação np.hstack)
                                       ▼
                        ┌──────────────────────────────┐
                        │  Vetor Combinado (640 dims)  │
                        └──────────────┬───────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │     NewsMLPClassifier (MLP)  │
                        │ Camadas: (128, 64) -> Output │
                        └──────────────┬───────────────┘
                                       │
                                       ▼
                        ┌──────────────────────────────┐
                        │ Predição: [0 = Fato, 1 = Fake│
                        │    Métricas: Acc, F1, Matriz │
                        └──────────────────────────────┘
```

---

## 📁 Estrutura de Arquivos

```
Fake-News-Detector/
├── data/
│   ├── fake/                 # 3.600 arquivos .txt de Fake News (Fake.br-Corpus)
│   └── true/                 # 3.600 arquivos .txt de Notícias Reais (Fake.br-Corpus)
├── outputs/
│   ├── fingerprints/         # Saídas de SimHash e comparações
│   └── plots/                # Gráficos de convergência, ROC/PR e métricas
├── src/
│   ├── install_dependencies.py # Script multiplataforma de instalação de dependências
│   ├── setup.bat               # Instalador em 1 clique para Windows
│   ├── setup.sh                # Instalador para Linux / macOS
│   ├── requirements.txt        # Lista de dependências Python
│   ├── news_normalizer.py      # Normalizador de texto e entidades PT-BR (label-blind)
│   ├── fingerprintgenerator.py # Gerador de SimHash e vetores binários
│   ├── embedding_generator.py  # Gerador de embeddings semânticos (TF-IDF+SVD / Transformers)
│   ├── dataset_handler.py      # Deduplicação, agrupamento e split sem vazamento
│   ├── baseline_model.py       # Baseline TF-IDF + Regressão Logística / Naive Bayes
│   ├── mlp_model.py            # Concatenação de features e rede neural MLP
│   ├── main.py                 # Pipeline principal de execução e treinamento
│   ├── test_suite.py           # Bateria de testes unitários e de integração
│   └── constant.py             # Configurações globais (bits, limiares e % de dados)
```

---

## 🛠️ Módulos Principais

### 1. `NewsNormalizer` (`news_normalizer.py`)
Responsável pela limpeza e padronização das notícias em português, de forma **simétrica e cega à classe** (label-blind):
- **Prefixos de Agências e Autorias**: Remove cabeçalhos de notícias como `BRASÍLIA (Folhapress) - `, `Por G1 — Brasília`, etc.
- **Marcas de Veículos**: Remove nomes de portais, agências e veículos (G1, Folha, Reuters, AFP, BBC, Boatos.org, Lupa, Aos Fatos etc.) para reduzir viés de fonte.
- **Boilerplates de Checagem**: Remove rodapés e jargões institucionais do *Boatos.org*, *Fato ou Fake*, *Aos Fatos*, *Projeto Comprova* e *Lupa*.
- **Substituição de Entidades**:
  - `URL`, `EMAIL`, `MENCAO` (`@usuario`), `HASHTAG` (`#tag`)
  - `TELEFONE` (formato brasileiro com DDD e 9 dígitos)
  - `VALOR_MONETARIO` (`R$ 50.000,00`, `10 milhões de reais`)
  - `DATA` (`dd/mm/aaaa` e `12 de janeiro de 2021`)
  - `NUMERO` (demais números)

### 2. `FingerprintGenerator` (`fingerprintgenerator.py`)
- Divide o texto em $n$-gramas de 4 caracteres.
- Gera hashes criptográficos combinados com SHA-512.
- Produz a **assinatura binária SimHash** como um vetor NumPy contendo valores `0.0` e `1.0` (padrão: 512 dimensões).

### 3. `EmbeddingGenerator` (`embedding_generator.py`)
- Extrai representações semânticas contínuas.
- **Modo Padrão (`tfidf_svd`)**: TF-IDF com sublinear TF, bigramas e decomposição *TruncatedSVD (LSA)* via Scikit-Learn (execução local, rápida e sem necessidade de GPU/downloads pesados).
- **Modo Neural (`sentence_transformer`)**: Suporte a modelos HuggingFace (ex: `neuralmind/bert-base-portuguese-cased` ou `paraphrase-multilingual-MiniLM-L12-v2`).

### 4. `DatasetHandler` (`dataset_handler.py`)
- **Deduplicação exata** por SHA-256 do texto normalizado.
- **Agrupamento de quase-duplicatas** por Distância de Hamming normalizada do SimHash (Union-Find).
- **Agrupamento dos pares alinhados** do Fake.br (`fake/N.txt` + `true/N.txt`), garantindo que nunca caiam em lados opostos do split.
- **Divisão `StratifiedGroupKFold`**: nenhum grupo aparece simultaneamente em treino e teste (vazamento zero).
- **Carregamento Out-of-Domain** do *Central dos Fatos* para avaliação de generalização externa.

### 5. `BaselineModel` (`baseline_model.py`)
- **TF-IDF + Regressão Logística** (e opcionalmente Naive Bayes Multinomial).
- Métricas completas com **Intervalo de Confiança 95%** (aproximação normal/Wilson).
- Serve de referência para verificar se a representação híbrida (SimHash + Embedding + MLP) agrega ganho real.

### 6. `NewsMLPClassifier` (`mlp_model.py`)
- **Concatenação**: Une a assinatura binária com o embedding denso:
  $$\mathbf{x}_{\text{final}} = [\mathbf{v}_{\text{simhash}} \mathbin{\Vert} \mathbf{v}_{\text{embedding}}]$$
- **Classificador MLP**: Rede Perceptron Multicamadas configurável (camadas padrão `(128, 64)` com ativação `ReLU` e otimizador `Adam`).
- **Treinamento monitorado**: registra `train_loss` **e** `val_loss` época a época, com **early stopping** e restauração dos melhores pesos.
- **Avaliação**: Acurácia, F1, MCC, ROC-AUC, PR-AUC, Matriz de Confusão, gap treino/teste, **IC 95% (bootstrap + normal)** e comparação com baseline/OOD.

---

## 📦 Instalação e Ambiente Virtual (`.venv`)

Você pode configurar o ambiente virtual e instalar as dependências de forma automática ou manual.

### Opção 1: Configuração Automática do `.venv` (Recomendada)

- **No Windows:**
  Execute o script instalador (cria o `.venv` e instala tudo automaticamente):
  ```cmd
  src\setup.bat
  ```
  *ou execute diretamente via Python a partir da raiz:*
  ```cmd
  python src\install_dependencies.py
  ```

- **No Linux / macOS:**
  ```bash
  chmod +x src/setup.sh
  ./src/setup.sh
  ```

---

### Opção 2: Configuração Manual do `.venv`

```bash
# 1. Criar o ambiente virtual na raiz
python -m venv .venv

# 2. Ativar o ambiente virtual:
# No Windows (PowerShell / CMD):
.venv\Scripts\activate

# No Linux / macOS:
source .venv/bin/activate

# 3. Instalar as dependências:
pip install -r src/requirements.txt
```

---

## 🏃 Como Executar

Com o ambiente virtual ativado (ou apontando para o Python da `.venv`):

### 1. Executar os Testes Rápidos e Métricas de Aprendizado
A partir da pasta raiz do projeto:
```bash
# Com o venv ativado:
python src/test_suite.py

# Ou chamando diretamente o executável do venv no Windows:
.venv\Scripts\python.exe src\test_suite.py
```

### 2. Executar o Pipeline Completo (Detector + Treinamento)
A partir da pasta raiz do projeto:
```bash
# Com o venv ativado:
python src/main.py

# Ou chamando diretamente o executável do venv no Windows:
.venv\Scripts\python.exe src\main.py
```

---

## 📊 Configurações (`constant.py`)

No arquivo `constant.py`, você pode ajustar a porcentagem da base, o tamanho em bits da fingerprint SimHash e os limiares de agrupamento:

```python
# Percentual de dados carregados do dataset para análise e treino
PORCENTAGEM_ANALISADA = 100  # 100% da base (use 10 para 10%)

# Tamanho padrão das fingerprints SimHash em bits
FINGERPRINT_BITS = 512

# Distância de Hamming normalizada para quase-duplicatas
TAU_HAMMING_THRESHOLD = 0.05
```

---

## 📈 Exemplo de Uso via Código

```python
from news_normalizer import NewsNormalizer
from fingerprintgenerator import FingerprintGenerator
from embedding_generator import EmbeddingGenerator
from mlp_model import NewsMLPClassifier

# 1. Normalizar notícias
normalizer = NewsNormalizer()
texts_norm = [normalizer.normalize_news(t) for t in raw_texts]

# 2. Gerar vetor binário SimHash (512 bits)
fp_gen = FingerprintGenerator(hash_sizes=[512])
simhash_feats = fp_gen.generate_simhash_matrix(texts_norm, bits=512)

# 3. Gerar embedding denso (128 dimensões) — ajuste apenas no treino
emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=128)
emb_train = emb_gen.fit_transform(train_texts_norm)
emb_test = emb_gen.transform(test_texts_norm)

# 4. Concatenar assinaturas [SimHash + Embedding]
X_train = NewsMLPClassifier.concatenate_features(simhash_train, emb_train)
X_test = NewsMLPClassifier.concatenate_features(simhash_test, emb_test)

# 5. Treinar e Avaliar a MLP (com val_loss, early stopping e IC 95%)
mlp = NewsMLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, patience=8)
mlp.fit(X_train, y_train)
metrics = mlp.compute_detailed_metrics(X_test, y_test, X_train=X_train, y_train=y_train)
mlp.print_metrics_dashboard(metrics)
```

---

## 📊 Resultados da Execução Completa (Fake.br, 7.200 notícias)

Protocolo: SimHash 512 bits + LSA 128 dims + MLP (128, 64), divisão 80/20 com `StratifiedGroupKFold`, deduplicação exata e agrupamento de quase-duplicatas/pares alinhados (vazamento zero).

| Métrica | MLP híbrida | Baseline TF-IDF + LogReg |
|---|---:|---:|
| Acurácia (IC 95%) | 93,26% [91,87; 94,58] | **97,15%** [96,29; 98,01] |
| F1-Score (Weighted) | 0,9326 | **0,9715** |
| ROC-AUC | 0,9817 | **0,9941** |
| MCC | 0,8652 | — |
| Acurácia OOD (Central dos Fatos, 680 balanceadas) | 58,97% ± 3,70 | — |

- **Controle de vazamento:** 2 duplicatas exatas removidas, 21 pares de quase-duplicatas agrupados, 3.579 grupos, 0 grupos compartilhados entre treino e teste.
- **Sobreajuste:** melhor `val_loss` na época 3, early stopping na época 11, gap treino/teste de 5,11 p.p.
- **Achado principal:** sob um protocolo sem vazamento, o baseline clássico supera a proposta híbrida em 3,89 p.p.; a generalização fora do domínio cai para 58,97%.
- **Auditoria de fonte:** os termos mais discriminativos do baseline ainda incluem pistas de estilo/editoria (`leia também`, `hoje NUMERO`, `ontem NUMERO`, dias da semana) e de tema (nomes de políticos), indicando viés residual de fonte.

Os gráficos são salvos em `outputs/plots/` (`learning_loss_curve.png`, `confusion_matrix.png`, `roc_and_pr_curves.png`, `metrics_summary_barchart.png`, `full_evaluation_dashboard.png`).

---

## 📄 Licença e Uso
Projeto desenvolvido para detecção de desinformação e análise de similaridade textual para fins acadêmicos e de pesquisa.
