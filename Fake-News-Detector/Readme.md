# 📰 Fake News Detector: Fusão SimHash + Embedding + MLP

Sistema avançado de detecção e classificação de notícias falsas (*Fake News*) que combina **assinaturas binárias de similaridade estrutural (SimHash)** e **representações semânticas densas (Embeddings)** através de uma rede neural **Perceptron Multicamadas (MLP)**.

O projeto é adaptado para o idioma português (PT-BR) e totalmente compatível com o dataset **Central dos Fatos** (*Boatos.org, G1 Fato ou Fake, Aos Fatos, Agência Lupa, Estadão Verifica e Projeto Comprova*) e bases convencionais (`True.csv` / `Fake.csv`).

---

## 🚀 Arquitetura e Fluxo do Sistema

```
                        ┌──────────────────────────────┐
                        │   Texto da Notícia Bruta     │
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
     │   Assinatura SimHash 64b    │       │     Embedding Denso 128d    │
     │      [0.0, 1.0, 1.0, ...]   │       │     [0.34, -0.12, 0.88...]  │
     └──────────────┬──────────────┘       └──────────────┬──────────────┘
                    │                                     │
                    └──────────────────┬──────────────────┘
                                       │ (Concatenação np.hstack)
                                       ▼
                        ┌──────────────────────────────┐
                        │  Vetor Combinado (192 dims)  │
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
├── install_dependencies.py   # Script multiplataforma de instalação de dependências
├── setup.bat                 # Instalador em 1 clique para Windows
├── setup.sh                  # Instalador para Linux / macOS
├── requirements.txt          # Lista de dependências Python
├── news_normalizer.py        # Normalizador de texto e limpeza do Central dos Fatos
├── fingerprintgenerator.py   # Gerador de SimHash e vetores binários
├── embedding_generator.py    # Gerador de embeddings semânticos (TF-IDF+SVD / Transformers)
├── mlp_model.py              # Concatenação de features e rede neural MLP
├── main.py                   # Pipeline principal de execução e treinamento
├── test_suite.py             # Bateria de testes unitários e de integração
└── constant.py               # Configurações globais (ex: % de dados analisados)
```

---

## 🛠️ Módulos Principais

### 1. `NewsNormalizer` (`news_normalizer.py`)
Responsável pela limpeza e padronização das notícias em português:
- **Prefixos de Agências e Autorias**: Remove cabeçalhos de notícias como `BRASÍLIA (Folhapress) - `, `Por G1 — Brasília`, etc.
- **Boilerplates de Checagem**: Remove rodapés e jargões institucionais do *Boatos.org*, *Fato ou Fake*, *Aos Fatos*, *Projeto Comprova* e *Lupa*.
- **Substituição de Entidades**:
  - `URL`, `EMAIL`, `MENCAO` (`@usuario`), `HASHTAG` (`#tag`)
  - `TELEFONE` (formato brasileiro com DDD e 9 dígitos)
  - `VALOR_MONETARIO` (`R$ 50.000,00`, `10 milhões de reais`)
  - `DATA` (`dd/mm/aaaa` e `12 de janeiro de 2021`)
  - `NOME_PESSOA` e `ORGANIZACAO` (siglas e entidades com acentuação da língua portuguesa)

### 2. `FingerprintGenerator` (`fingerprintgenerator.py`)
- Divide o texto em $n$-gramas de 4 caracteres.
- Gera hashes criptográficos combinados com SHA-512.
- Produz a **assinatura binária SimHash** como um vetor NumPy contendo valores `0.0` e `1.0` (ex: 64 ou 128 dimensões).

### 3. `EmbeddingGenerator` (`embedding_generator.py`)
- Extrai representações semânticas contínuas.
- **Modo Padrão (`tfidf_svd`)**: TF-IDF com sublinear TF, bigramas e decomposição *TruncatedSVD (LSA)* via Scikit-Learn (execução local, rápida e sem necessidade de GPU/downloads pesados).
- **Modo Neural (`sentence_transformer`)**: Suporte a modelos HuggingFace (ex: `neuralmind/bert-base-portuguese-cased` ou `paraphrase-multilingual-MiniLM-L12-v2`).

### 4. `NewsMLPClassifier` (`mlp_model.py`)
- **Concatenação**: Une a assinatura binária com o embedding denso:
  $$\mathbf{x}_{\text{final}} = [\mathbf{v}_{\text{simhash}} \mathbin{\Vert} \mathbf{v}_{\text{embedding}}]$$
- **Classificador MLP**: Rede Perceptron Multicamadas configurável (camadas padrão `(128, 64)` com ativação `ReLU` e otimizador `Adam`).
- **Avaliação**: Cálculo automático de Acurácia, F1-Score Ponderado, Matriz de Confusão e Relatório de Classificação.

---

## 📦 Instalação das Dependências

Você pode instalar as dependências de forma automática ou manual.

### Opção 1: Instalação Automática (Recomendada)

- **No Windows (prompt ou 2 cliques):**
  ```cmd
  setup.bat
  ```
  *ou execute diretamente via Python:*
  ```cmd
  python install_dependencies.py
  ```

- **No Linux / macOS:**
  ```bash
  chmod +x setup.sh
  ./setup.sh
  ```

### Opção 2: Instalação Manual via Pip

```bash
pip install -r requirements.txt
```

---

## 🏃 Como Executar

### 1. Executar os Testes Rápidos

Para validar se todos os módulos, dimensões de vetores e a MLP estão funcionando corretamente:
```bash
python test_suite.py
```

### 2. Executar o Pipeline Completo

Para carregar os dados, normalizar, gerar assinaturas, concatenar e treinar a MLP:
```bash
python main.py
```

---

## 📊 Configurações (`constant.py`)

No arquivo `constant.py`, você pode ajustar a porcentagem da base a ser utilizada:

```python
# Percentual de dados carregados do dataset para análise e treino
PORCENTAGEM_ANALISADA = 0.1  # 10% da base (ou 1.0 para 100%)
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

# 2. Gerar vetor binário SimHash (64 bits)
fp_gen = FingerprintGenerator(hash_sizes=[64])
simhash_feats = fp_gen.generate_simhash_matrix(texts_norm, bits=64)

# 3. Gerar embedding denso (128 dimensões)
emb_gen = EmbeddingGenerator(method="tfidf_svd", embedding_dim=128)
emb_feats = emb_gen.fit_transform(texts_norm)

# 4. Concatenar assinaturas [SimHash + Embedding]
X_combined = NewsMLPClassifier.concatenate_features(simhash_feats, emb_feats)

# 5. Treinar e Avaliar a MLP
mlp = NewsMLPClassifier(hidden_layer_sizes=(128, 64))
results = mlp.train_and_evaluate(X_combined, labels, test_size=0.2)
```

---

## 📄 Licença e Uso
Projeto desenvolvido para detecção de desinformação e análise de similaridade textual para fins acadêmicos e de pesquisa.
