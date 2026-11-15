# 📰 Fake News Detector: Fusão SimHash + Embedding + MLP

Sistema avançado de detecção e classificação de notícias falsas (*Fake News*) que combina **assinaturas binárias de similaridade estrutural (SimHash)** e **representações semânticas densas (Embeddings)** através de uma rede neural **Perceptron Multicamadas (MLP)**.

O projeto é adaptado para o idioma português (PT-BR) com suporte prioritário ao benchmark **Fake.br-Corpus (NILC/USP)** organizado nas pastas `data/fake/` e `data/true/` (7.200 notícias alinhadas e balanceadas) e ao corpus **FakeRecogna** (`data/FakeRecogna.csv`, 11.902 notícias), combinados no treinamento In-Domain com balanceamento de fontes. Mantém compatibilidade com o dataset **Central dos Fatos** para avaliação Out-of-Domain e com bases convencionais (`True.csv` / `Fake.csv`).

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
     │    Assinatura SimHash 64b   │       │     Embedding Denso 128d    │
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
├── data/
│   ├── fake/                 # 3.600 arquivos .txt de Fake News (Fake.br-Corpus)
│   ├── true/                 # 3.600 arquivos .txt de Notícias Reais (Fake.br-Corpus)
│   ├── FakeRecogna.csv       # 11.902 notícias (Classe 0 = fake / Classe 1 = real)
│   └── central_de_fatos.csv  # Corpus externo para avaliação Out-of-Domain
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
│   ├── dataset_handler.py      # Deduplicação, balanceamento de fontes e split sem vazamento
│   ├── baseline_model.py       # Baseline TF-IDF + Regressão Logística / Naive Bayes
│   ├── mlp_model.py            # Concatenação de features e rede neural MLP
│   ├── shortcut_audit.py       # Classificador "só de atalhos" (metadados/artefatos)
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

No modo `aggressive=True` (padrão do pipeline), esses placeholders são **removidos** em vez de mantidos, junto com boilerplates de engajamento. No FakeRecogna também são removidos, de forma simétrica (label-blind), os marcadores de veredito típicos de agências de checagem — `#boato`, `Boato –`, `Isso é falso`, `É falso que`, `fato ou fake`, `veja o que é #FATO ou #FAKE` e o léxico `fake/boato/falso/falsa/verdadeiro/verdadeira` — para que a frequência desses termos não se torne atalho de fonte. Veja `NORMALIZACAO_AGRESSIVA` em `constant.py`.

### 2. `FingerprintGenerator` (`fingerprintgenerator.py`)
- Divide o texto em $n$-gramas de 4 caracteres.
- Gera hashes criptográficos combinados com SHA-512.
- Produz a **assinatura binária SimHash** como um vetor NumPy contendo valores `0.0` e `1.0` (padrão do pipeline: 64 dimensões, ajustável via `FINGERPRINT_BITS`).

### 3. `EmbeddingGenerator` (`embedding_generator.py`)
- Extrai representações semânticas contínuas.
- **Modo Padrão (`tfidf_svd`)**: TF-IDF com sublinear TF, bigramas e decomposição *TruncatedSVD (LSA)* via Scikit-Learn (execução local, rápida e sem necessidade de GPU/downloads pesados).
- **Modo Neural (`sentence_transformer`)**: Suporte a modelos HuggingFace (ex: `neuralmind/bert-base-portuguese-cased` ou `paraphrase-multilingual-MiniLM-L12-v2`).

### 4. `DatasetHandler` (`dataset_handler.py`)
- **Deduplicação exata** por SHA-256 do texto normalizado.
- **Agrupamento de quase-duplicatas** por Distância de Hamming normalizada do SimHash (Union-Find).
- **Agrupamento dos pares alinhados** do Fake.br (`fake/N.txt` + `true/N.txt`), garantindo que nunca caiam em lados opostos do split.
- **Carregamento do FakeRecogna** com `utf-8-sig` (o CSV tem BOM), inversão de rótulos (`Classe 0` = fake, `Classe 1` = real) e concatenação de título/subtítulo/notícia. `URL`, `Autor`, `Categoria` e `Data` são descartados para evitar viés de veículo/fonte.
- **Balanceamento de fontes**: cada classe do FakeRecogna é limitada ao menor número de exemplos por classe do Fake.br (3.600 por classe no protocolo padrão), evitando que a fonte maior domine o treino.
- **Divisão `StratifiedGroupKFold` estratificada por (rótulo, fonte)**: nenhum grupo aparece em treino e teste, e Fake.br/FakeRecogna aparecem nos dois lados nas duas classes.
- **Carregamento Out-of-Domain** do *Central dos Fatos* para avaliação de generalização externa.

### 4b. Controle de viés ao integrar o FakeRecogna
O FakeRecogna tem duas fontes distintas por classe (fake vindo de agências de checagem; real vindo de portais como UOL/G1). Para impedir que o modelo aprenda a **origem** em vez da **veracidade**, o pipeline aplica:
1. **Leitura correta** (`utf-8-sig`) e **inversão de rótulos** (`Classe 0` = fake, `Classe 1` = real);
2. **Uso exclusivo do texto**, descartando URL, autor, categoria e data;
3. **Normalização simétrica** que remove nomes de veículos, `#boato`, `Boato –`, vereditos (`Isso é falso`, `É falso que`) e o léxico de veredito;
4. **Balanceamento de fontes** (3.600 exemplos por classe de cada corpus), evitando dominância do corpus maior;
5. **Split estratificado por (rótulo, fonte)**, com zero grupos compartilhados entre treino e teste;
6. **Avaliação por fonte** e com **comprimento pareado**, reportadas separadamente para Fake.br e FakeRecogna. Essas métricas são a forma mais honesta de detectar viés residual de origem.

Ainda assim, o FakeRecogna é um corpus de checagem: restando diferenças de estilo entre checadores e portais, os resultados por fonte (não apenas a acurácia global) devem ser usados para conclusões sobre generalização.

### 5. `BaselineModel` (`baseline_model.py`)
- **TF-IDF + Regressão Logística** (e opcionalmente Naive Bayes Multinomial).
- Métricas completas com **Intervalo de Confiança 95%** (aproximação normal/Wilson).
- Serve de referência para verificar se a representação híbrida (SimHash + Embedding + MLP) agrega ganho real.

### 6. `ShortcutAuditor` (`shortcut_audit.py`)
Diagnostica **vazamento de estilo/origem** treinando um classificador que **não vê o conteúdo lexical** — apenas pistas que deveriam ser neutras entre as classes:
- **Metadados/atalhos** (`include_length=True`): comprimento, nº de tokens, pontuação, caixa alta, dígitos, URLs, boilerplates, nomes de veículos. Mede o vazamento total, incluindo o confundidor de **comprimento**.
- **Artefatos** (`include_length=False`): as mesmas pistas normalizadas por token, sem contagens absolutas. Mede o que sobrou de fonte/formatação **após** a normalização e deve cair perto de 50%.
- **Severidade automática** (`baixo`/`moderado`/`alto`/`crítico`), ranking das pistas mais discriminativas e comando `length_matched_indices()` para uma avaliação com distribuições de comprimento pareadas.

O `NewsNormalizer` aceita `aggressive=True`, que remove os placeholders (`DATA`, `NUMERO`...), boilerplates e chamadas de engajamento em vez de mantê-los como tokens — evitando que a frequência dos próprios placeholders vire atalho.

### 7. `NewsMLPClassifier` (`mlp_model.py`)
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

## 🕵️ Diagnóstico e Prevenção de Atalhos

O pipeline agora separa explicitamente **o que é veracidade** do **que é estilo/origem**:

1. **Antes/depois da normalização** — o `ShortcutAuditor` treina um classificador só com artefatos (sem conteúdo e sem contagem de comprimento). A acurácia deve cair para perto de 50% depois da higienização; caso contrário, ainda há marcas de fonte exploráveis.
2. **Vazamento de comprimento** — um segundo auditor inclui tamanho/contagem de tokens. Ele costuma permanecer alto porque fake e real têm tamanhos muito diferentes. Isso **não é removível por pré-processamento de texto**: é um confundidor do dataset.
3. **Avaliação com comprimento pareado** — um subconjunto de teste é selecionado com as mesmas faixas de comprimento para fake e real (`ShortcutAuditor.length_matched_indices`). A acurácia nesse subconjunto é a estimativa mais honesta de desempenho **por conteúdo**.

Controles em `constant.py`:

```python
NORMALIZACAO_AGRESSIVA = True          # remove placeholders/boilerplates em vez de tokenizar
EXECUTAR_AUDITORIA_ATALHOS = True      # roda o classificador "só de atalhos"
LIMIAR_ATALHO = 0.60                   # acima disso o vazamento é sinalizado
AVALIACAO_COMPRIMENTO_PARCEADO = True  # avalia em faixas de comprimento equivalentes
```

O relatório completo é salvo em `outputs/shortcut_audit_report.txt`.

---

## 📊 Configurações (`constant.py`)

No arquivo `constant.py`, você pode ajustar a porcentagem da base, o tamanho em bits da fingerprint SimHash e os limiares de agrupamento:

```python
# Percentual de dados carregados do dataset para análise e treino
PORCENTAGEM_ANALISADA = 100  # 100% da base (use 10 para 10%)

# Tamanho padrão das fingerprints SimHash em bits
FINGERPRINT_BITS = 64

# Distância de Hamming normalizada para quase-duplicatas
TAU_HAMMING_THRESHOLD = 0.05

# Inclusão e balanceamento do FakeRecogna no treino In-Domain
INCLUIR_FAKERECOGNA = True
FAKERECOGNA_ARQUIVO = "FakeRecogna.csv"
EQUILIBRAR_FONTES_POR_CLASSE = True   # limita cada classe ao tamanho do Fake.br
MAX_AMOSTRAS_FAKERECOGNA_POR_CLASSE = None  # limite absoluto opcional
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

## 📊 Resultados da Execução Completa (Fake.br + FakeRecogna, 14.400 notícias)

Protocolo: normalização agressiva (label-blind) + SimHash 64 bits + LSA 128 dims + MLP (128, 64), divisão 80/20 com `StratifiedGroupKFold` **estratificado por (rótulo, fonte)**, deduplicação exata e agrupamento de quase-duplicatas/pares alinhados (vazamento zero). O treino combina **3.600 fake + 3.600 real do Fake.br** e **3.600 fake + 3.600 real do FakeRecogna**.

| Métrica | MLP híbrida | Baseline TF-IDF + LogReg |
|---|---:|---:|
| Acurácia (IC 95%) | 92,53% [91,53; 93,51] | **94,27%** ± 0,85 |
| F1-Score (Weighted) | 0,9253 | **0,9427** |
| ROC-AUC | 0,9803 | **0,9877** |
| MCC | 0,8507 | — |

### 🔬 Desempenho por fonte (auditoria de viés de origem)

| Fonte (teste) | MLP híbrida | Baseline TF-IDF | MLP — comprimento pareado |
|---|---:|---:|---:|
| Fake.br (n=1.440) | 94,72% | **96,25%** | 80,45% (n=312) |
| FakeRecogna (n=1.440) | 90,35% | **92,29%** | **89,59%** (n=1.076) |
| Global (n=2.880) | 92,53% | **94,27%** | 90,41% (n=1.752) |

- O Fake.br continua sendo o subconjunto mais dependente do atalho de comprimento: cai de 94,72% para 80,45% no protocolo pareado.
- O FakeRecogna cai pouco (90,35% → 89,59%), indicando que, após remover os marcadores de veredito e balancear as fontes, o sinal aprendido nele depende menos do tamanho.
- Reportar por fonte evita esconder viés de origem atrás de uma média global.

### 🕵️ Auditoria de atalhos

| Classificador "só de atalhos" | Acurácia | ROC-AUC | Risco |
|---|---:|---:|---|
| Artefatos **antes** da normalização | 82,99% | 0,8783 | crítico |
| Artefatos **depois** da normalização | 54,83% | 0,6005 | **baixo** |
| Metadados **+ comprimento** | 87,95% | 0,9557 | crítico |

- **Vazamento de comprimento:** no conjunto combinado, real ≈ 3.749 caracteres vs. fake ≈ 909. Esse é o atalho dominante e não é removível por pré-processamento de texto.
- **Controle de vazamento:** 3 duplicatas exatas removidas, 142 pares de quase-duplicatas agrupados, 10.657 grupos, 0 grupos compartilhados entre treino e teste.
- **Sobreajuste:** melhor `val_loss` na época 4, early stopping na época 12, gap treino/teste de 4,50 p.p.
- **Achado principal:** após higienizar artefatos, o classificador só de atalhos cai de 82,99% para 54,83% (risco baixo); porém o comprimento ainda permite 87,95%. Portanto, os resultados devem ser reportados também no protocolo de comprimento pareado e por fonte.

### 🌐 Avaliação Out-of-Domain (Central dos Fatos)

Protocolo: corpus externo com **rotulagem estrita** (ratings ambíguos como "de olho" e "impreciso" são descartados, não mapeados para fake). Nenhum vocabulário, embedding ou limiar é reajustado no domínio externo.

| Métrica (OOD) | MLP híbrida | Baseline TF-IDF + LogReg |
|---|---:|---:|
| Acurácia global (n=680, 340/340) | 73,68% | **75,59%** |
| F1-Score | 0,7339 | **0,7540** |
| ROC-AUC | 0,7932 | **0,8044** |
| Comprimento pareado (n=500) — Acurácia | 68,60% | **70,00%** |
| Comprimento pareado (n=500) — F1 | 0,6830 | **0,6974** |

- **Queda de generalização:** 92,53% (in-domain) → 73,68% (OOD), ou **+18,86 p.p.** de erro. A queda é esperada em fake news por mudança de domínio/tempo, mas diminuiu com a inclusão do FakeRecogna (antes: 62,21% OOD com apenas Fake.br).
- **Comprimento pareado OOD:** cai para 68,60% (MLP) e 70,00% (baseline), confirmando que parte do sinal aprendido ainda é específica dos corpora de treino.
- **Baseline vence a MLP no domínio externo:** o TF-IDF + LogReg generaliza melhor que a representação híbrida (SimHash + LSA) quando o vocabulário muda.

Os gráficos são salvos em `outputs/plots/` (`learning_loss_curve.png`, `confusion_matrix.png`, `roc_and_pr_curves.png`, `metrics_summary_barchart.png`, `full_evaluation_dashboard.png`), o relatório de atalhos em `outputs/shortcut_audit_report.txt` e o relatório OOD em `outputs/ood_report.txt`.

---

## 📄 Licença e Uso
Projeto desenvolvido para detecção de desinformação e análise de similaridade textual para fins acadêmicos e de pesquisa.
