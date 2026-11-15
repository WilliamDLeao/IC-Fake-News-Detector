import re

class NewsNormalizer:
    """
    Normalizador de notícias para detecção de Fake News em Português (Fake.br-Corpus e Central dos Fatos).

    A higienização é rigorosa e 100% cega a classes (label-blind / sem distinção entre fake e real),
    removendo artefatos de fonte, assinaturas de veículos/agências, créditos de foto e padrões editoriais
    que causariam vazamento de dados (data leakage) e fariam o modelo detectar a 'origem' em vez de veracidade.
    """
    def __init__(self, aggressive: bool = False):
        """
        :param aggressive: quando True, remove completamente placeholders de entidades
            (URL, DATA, NUMERO...) e boilerplates editoriais, em vez de substituí-los por
            tokens. Isso impede que a frequência dos próprios placeholders vire atalho.
        """
        self.aggressive = aggressive

        # 1. Padrões de cabeçalhos de agências, datelines e expedientes jornalísticos
        self.dateline_patterns = [
            # Cidades/Estados comuns em cabeçalhos de notícias (ex: "SÃO PAULO (Reuters) -", "BRASÍLIA, DF -", "RIO -")
            r'^[A-ZÀ-Ú\s]{2,30}(?:\s*,\s*[A-Z]{2})?\s*(?:\([A-Za-zÀ-Ú\s\.\-]+\))?\s*[-–—:]\s*',
            # Assinatura de autor/jornalista (ex: "Por Fulano de Tal, G1, São Paulo -")
            r'^Por\s+[A-ZÀ-Úa-zà-ú\s\.\-]+(?:,\s*[A-ZÀ-Úa-zà-ú\s\.\-]+)*\s*[-–—:]\s*',
            # Cabeçalhos explícitos de agência/redação
            r'^(?:Fonte|Agência|Redação|Da Redação|Reportagem|Correspondente):\s*[A-Za-zÀ-Ú\s]+[-–—:]\s*',
        ]

        # 2. Marcas explícitas de fontes e veículos de imprensa / portais (Fake.br e Central dos Fatos)
        # Fontes de notícias reais: G1, Folha de S.Paulo, Estadão, Reuters, Folhapress, Agência Brasil, EFE, AFP, BBC
        # Fontes de fake news conhecidas: Diário do Brasil, A Folha do Brasil, The Jornal Brasil, Top Five TV, Boatos.org
        # Agências de checagem: Lupa, Aos Fatos, Comprova, Fato ou Fake, Estadão Verifica
        self.outlet_tokens = [
            r'\bg1\b', r'\bfolha\s+de\s+s\.?\s*paulo\b', r'\bfolhapress\b', r'\bestad[aã]o\b',
            r'\bo\s+estado\s+de\s+s\.?\s*paulo\b', r'\breuters\b', r'\bag[eê]ncia\s+brasil\b',
            r'\bafp\b', r'\befe\b', r'\bbbc\s+brasil\b', r'\bbbc\b', r'\bglobo(?:\.com)?\b',
            r'\bdi[aá]rio\s+do\s+brasil\b', r'\ba\s+folha\s+do\s+brasil\b', r'\bthe\s+jornal\s+brasil\b',
            r'\btop\s+five\s+tv\b', r'\bboatos\.org\b', r'\bag[eê]ncia\s+lupa\b', r'\baos\s+fatos\b',
            r'\bfato\s+(?:ou\s+)?fake\b', r'\bprojeto\s+comprova\b', r'\bestad[aã]o\s+verifica\b',
            r'\be[\s-]?farsas\b', r'\bchecamos\b', r'\bfatooufake\b'
        ]

        # 3. Padrões editoriais, chamadas de mídia e boilerplates
        self.editorial_patterns = [
            # Padrões de créditos de foto e imagem (ex: "Foto: Reprodução / Twitter", "(Foto: Reuters)")
            r'\((?:foto|imagem|cr[eé]dito|fonte)[^)]*\)',
            r'\[(?:foto|imagem|cr[eé]dito|fonte)[^\]]*\]',
            r'(?:foto|imagem|cr[eé]dito|reprodu[cç][aã]o)\s*[:\-–—]\s*[^,\n\.]+',

            # Padrões entre parênteses e colchetes no início e fim de parágrafos
            r'^\s*[\(\[][^()\[\]]*[\)\]]\s*',
            r'\s*[\(\[][^()\[\]]*[\)\]]\s*$',

            # Chamadas editoriais e de multimídia
            r'^\s*(?:v[ií]deo|audio|[aá]udio|photos?|fotos?|pictures?|imagens?|watch|assista|listen|ou[cç]a|read|leia|live|ao vivo|exclusive|exclusivo|breaking|urgente|plant[aã]o|[uú]ltima hora|just in)\s*[:\-–—]\s*',
            r'\s*[-–—:]\s*(?:v[ií]deo|audio|[aá]udio|photos?|fotos?|pictures?|imagens?|watch|assista|listen|ou[cç]a|read|leia|live|ao vivo|exclusive|exclusivo|breaking|urgente|plant[aã]o|[uú]ltima hora)\s*$',

            # Chamadas de redes sociais e compartilhamento
            r'(?:compartilhe|inscreva-se|siga-nos|siga|curta|leia mais|veja mais|leia tamb[eé]m|confira|acesse)\s+(?:no|na|pelo|pela|em)?\s*(?:facebook|twitter|instagram|whatsapp|telegram|youtube|site|aqui)\b[^\.\n]*',
            r'adicione\s+nosso\s+n[uú]mero\s+(?:de\s+)?whats[a-z]*:?[^\.\n]*',
            r'se\s+voc[eê]\s+quiser\s+sugerir\s+um\s+tema[^\.\n]*',
            r'conte[uú]do\s+verificado:?[^\.\n]*',
            r'#(?:boato|fato|fake|fatooufake|comprova)\b',
            r'^\s*(?:[eé]\s+)?#(?:fato|fake|boato)\b[:\s\-–—]*',

            # Marcadores de veredito típicos de agências de checagem (FakeRecogna).
            # São label-blind: a mesma remoção é aplicada a fake e real.
            r'\bboato\s*[–—:-]\s*',
            r'\b(?:isso|isto|mas\s+(?:isso|isto))\s+[eé]\s+(?:falso|fake|mentira|boato)\b',
            r'\b[eé]\s+(?:falso|fake|mentira|boato)\s+que\b',
            r'^\s*(?:boato|fake|falso|falsa)\b\s*[:\-–—]\s*',
        ]

        # 3b. Boilerplates e chamadas de engajamento (aplicados no modo agressivo)
        self.aggressive_patterns = [
            r'(?:leia|veja)\s+(?:mais|tamb[eé]m)\b[^\.\n]*',
            r'saiba\s+mais\b[^\.\n]*',
            r'clique\s+(?:aqui|para)\b[^\.\n]*',
            r'assista(?:\s+ao)?\s+(?:v[ií]deo|reportagem)\b[^\.\n]*',
            r'ou[cç]a(?:\s+ao)?\s+(?:[aá]udio|podcast)\b[^\.\n]*',
            r'continua\s+(?:ap[oó]s|depois)\s+(?:a\s+)?publicidade\b[^\.\n]*',
            r'\bpublicidade\b',
            r'\bpor\s+reda[cç][aã]o\b',
            r'\bda\s+reda[cç][aã]o\b',
            r'\bfonte\s*:[^\.\n]*',
            r'veja\s+o\s+que\s+[eé][^\.\n]*',
            r'\bequip(?:e|ar)\s+(?:checar|checou|verificar|verificou)\s+(?:o|a|os|as)?\s*(?:principal(?:is)?|declara[cç][aã]o|declara[cç][oõ]es)\b',
            # Léxico de veredito típico de agências de checagem (presente em massa no FakeRecogna).
            # Removido simetricamente para não virar atalho de fonte/classe.
            r'\b(?:fake|boato|falso|falsa|falsos|falsas|verdadeiro|verdadeira|verdadeiros|verdadeiras)\b',
            r'<[^>]{1,80}>',              # tags HTML residuais
            r'[\u200b-\u200f\u2060\ufeff]',  # caracteres invisíveis / zero-width
        ]

        # 4. Entidades normativas padronizadas
        self.entity_patterns = {
            'url': r'https?://\S+|www\.\S+',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
            'mention': r'@\w+',
            'hashtag': r'#\w+',
            'phone': r'\b(?:\+?55\s?)?(?:\(?\d{2}\)?[\s-]?)?(?:9\s?)?\d{4,5}[\s-]?\d{4}\b',
            'currency': r'R\$\s?\d+(?:[.,]\d+)*(?:\s*(?:milhões|bilhões|trilhões|mil|mil reais|reais))?|\b\d+(?:[.,]\d+)*\s*(?:reais|milhões de reais|bilhões de reais)\b',
            'date_textual': r'\b\d{1,2}\s+de\s+(?:janeiro|fevereiro|março|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)(?:\s+de\s+\d{2,4})?\b',
            'date_numeric': r'\b\d{1,2}[/\.-]\d{1,2}[/\.-]\d{2,4}\b',
            'number': r'\b\d+(?:[.,]\d+)*\b'
        }

    def normalize_news(self, text: str, is_true_news: bool = None, aggressive: bool = None) -> str:
        """
        Normaliza o texto de forma agnóstica à classe (label-blind).
        O argumento `is_true_news` é mantido para compatibilidade, mas propositalmente ignorado,
        garantindo higienização simétrica sem criar assimetrias artificiais entre classes.

        `aggressive=True` remove os placeholders de entidade e boilerplates em vez de
        mantê-los como tokens, evitando que a frequência dos próprios placeholders
        (ex.: "numero", "data") se torne um atalho estatístico.
        """
        if not isinstance(text, str):
            return ""
        use_aggressive = self.aggressive if aggressive is None else aggressive

        # Remove BOM / caracteres invisíveis se presentes
        text = text.lstrip('\ufeff')
        text = re.sub(r'[\u200b-\u200f\u2060\ufeff]', '', text)

        # ETAPA 1: Remoção de datelines de agências no início do texto
        for pattern in self.dateline_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        # ETAPA 2: Remoção de menções a veículos e marcas de imprensa
        for token_pat in self.outlet_tokens:
            text = re.sub(token_pat, ' ', text, flags=re.IGNORECASE)

        # ETAPA 3: Remoção de padrões editoriais, créditos de mídia e boilerplates
        for pattern in self.editorial_patterns:
            text = re.sub(pattern, ' ', text, flags=re.IGNORECASE | re.MULTILINE)

        if use_aggressive:
            for pattern in self.aggressive_patterns:
                text = re.sub(pattern, ' ', text, flags=re.IGNORECASE | re.MULTILINE)

        # ETAPA 4: Normalização de entidades
        entity_sequence = [
            ('url', ' URL ', 0),
            ('email', ' EMAIL ', 0),
            ('mention', ' MENCAO ', 0),
            ('hashtag', ' HASHTAG ', 0),
            ('phone', ' TELEFONE ', 0),
            ('currency', ' VALOR_MONETARIO ', re.IGNORECASE),
            ('date_textual', ' DATA ', re.IGNORECASE),
            ('date_numeric', ' DATA ', 0),
            ('number', ' NUMERO ', 0),
        ]
        for key, token, flags in entity_sequence:
            replacement = ' ' if use_aggressive else token
            text = re.sub(self.entity_patterns[key], replacement, text, flags=flags)

        # ETAPA 5: Limpeza estrutural final
        text = re.sub(r'[^\w\s]', ' ', text)  # Remove pontuações e caracteres especiais
        text = re.sub(r'\s+', ' ', text)      # Compacta múltiplos espaços em branco
        text = text.strip().lower()

        return text
