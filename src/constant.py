# Percentual de dados carregados do dataset para análise e treino.
# Suporta formato decimal (ex: 0.1 para 10%, 1.0 para 100%) ou inteiro (ex: 10 para 10%, 100 para 100%)
PORCENTAGEM_ANALISADA = 100

# Tamanho padrão das assinaturas/fingerprints SimHash em bits (64 bits)
FINGERPRINT_BITS = 64

# Limiar para quase-duplicatas via distância de Hamming normalizada (ex: 0.05)
TAU_HAMMING_THRESHOLD = 0.05

# Limiar de similaridade de cosseno para agrupamento semântico
TAU_SEMANTIC_THRESHOLD = 0.85

# Normalização agressiva: remove placeholders de entidades (DATA, NUMERO...) e
# boilerplates em vez de mantê-los como tokens, evitando atalhos de formato/fonte.
NORMALIZACAO_AGRESSIVA = True

# Auditoria de atalhos: treina um classificador usando APENAS metadados/artefatos
# (sem conteúdo) para medir vazamento de estilo/origem.
EXECUTAR_AUDITORIA_ATALHOS = True

# Limiar de acurácia do modelo "só de atalhos" acima do qual há vazamento relevante.
LIMIAR_ATALHO = 0.60

# Avaliação com distribuições de comprimento pareadas entre fake e real. Isola o
# confundidor de tamanho e mede o desempenho realmente baseado em conteúdo.
AVALIACAO_COMPRIMENTO_PARCEADO = True

# Avaliação Out-of-Domain no corpus externo (Central dos Fatos).
EXECUTAR_AVALIACAO_OOD = True
MAX_AMOSTRAS_OOD = 1500
# Descarta ratings ambíguos ("de olho", "impreciso") em vez de rotulá-los como fake.
OOD_ROTULOS_ESTRITOS = True

# Inclusão do corpus FakeRecogna no treinamento In-Domain.
# O CSV usa UTF-8 com BOM e a convenção Classe=0 (fake) / Classe=1 (real), invertida
# em relação ao padrão interno do projeto (o loader trata isso automaticamente).
INCLUIR_FAKERECOGNA = True
FAKERECOGNA_ARQUIVO = "FakeRecogna.csv"

# Equilíbrio entre fontes: limita cada classe do FakeRecogna ao menor número de
# exemplos por classe do Fake.br, evitando que a fonte maior domine o treino.
EQUILIBRAR_FONTES_POR_CLASSE = True
# Limite absoluto opcional por classe (None = usar o limite derivado do Fake.br).
MAX_AMOSTRAS_FAKERECOGNA_POR_CLASSE = None
