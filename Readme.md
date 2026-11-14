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
<<<<<<< HEAD
     │   Assinatura SimHash 64b    │       │     Embedding Denso 128d    │
=======
     │   Assinatura SimHash 512b   │       │     Embedding Denso 128d    │
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
     │      [0.0, 1.0, 1.0, ...]   │       │     [0.34, -0.12, 0.88...]  │
     └──────────────┬──────────────┘       └──────────────┬──────────────┘
                    │                                     │
                    └──────────────────┬──────────────────┘
                                       │ (Concatenação np.hstack)
                                       ▼
                        ┌──────────────────────────────┐
<<<<<<< HEAD
                        │  Vetor Combinado (192 dims)  │
=======
                        │  Vetor Combinado (640 dims)  │
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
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
│   ├── news_normalizer.py      # Normalizador de texto e entidades PT-BR
│   ├── fingerprintgenerator.py # Gerador de SimHash e vetores binários
│   ├── embedding_generator.py  # Gerador de embeddings semânticos (TF-IDF+SVD / Transformers)
│   ├── mlp_model.py            # Concatenação de features e rede neural MLP
│   ├── main.py                 # Pipeline principal de execução e treinamento
│   ├── test_suite.py           # Bateria de testes unitários e de integração
│   └── constant.py             # Configurações globais (ex: % de dados analisados)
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
<<<<<<< HEAD
- Produz a **assinatura binária SimHash** como um vetor NumPy contendo valores `0.0` e `1.0` (ex: 64 ou 128 dimensões).
=======
- Produz a **assinatura binária SimHash** como um vetor NumPy contendo valores `0.0` e `1.0` (padrão: 512 dimensões).
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)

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

<<<<<<< HEAD
No arquivo `constant.py`, você pode ajustar a porcentagem da base a ser utilizada:
=======
No arquivo `constant.py`, você pode ajustar a porcentagem da base e o tamanho em bits da fingerprint SimHash:
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)

```python
# Percentual de dados carregados do dataset para análise e treino
PORCENTAGEM_ANALISADA = 0.1  # 10% da base (ou 1.0 para 100%)
<<<<<<< HEAD
=======

# Tamanho padrão das fingerprints SimHash em bits
FINGERPRINT_BITS = 512
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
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

<<<<<<< HEAD
# 2. Gerar vetor binário SimHash (64 bits)
fp_gen = FingerprintGenerator(hash_sizes=[64])
simhash_feats = fp_gen.generate_simhash_matrix(texts_norm, bits=64)
=======
# 2. Gerar vetor binário SimHash (512 bits)
fp_gen = FingerprintGenerator(hash_sizes=[512])
simhash_feats = fp_gen.generate_simhash_matrix(texts_norm, bits=512)
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)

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
