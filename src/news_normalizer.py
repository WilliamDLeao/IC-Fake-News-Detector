import re

class NewsNormalizer:
    """
<<<<<<< HEAD
    Normalizador de notícias adaptado para o idioma português e para o dataset Central dos Fatos
    (Boatos.org, G1 Fato ou Fake, Aos Fatos, Agência Lupa, Estadão Verifica, Projeto Comprova).
=======
    Normalizador de notícias adaptado para o idioma português e para os datasets Fake.br-Corpus (NILC/USP)
    e Central dos Fatos (Boatos.org, G1 Fato ou Fake, Aos Fatos, Agência Lupa, Estadão Verifica, Projeto Comprova).
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
    """
    def __init__(self):
        self.patterns = {
            # Prefixos de agências de notícias e autoria jornalística brasileira
            'news_agency_prefix': r'^[A-ZÀ-Ú\s]+(?:\s*,\s*[A-Z]{2})?\s*\([A-Za-zÀ-Ú\s\.\-]+\)\s*[-–—:]\s*',
            'g1_author_prefix': r'^Por\s+[A-ZÀ-Úa-zà-ú\s\.\-]+(?:,\s*[A-ZÀ-Úa-zà-ú\s\.\-]+)?\s*[-–—:]\s*',
            'agency_header': r'^(?:Fonte|Agência|Redação|Da Redação):\s*[A-Za-zÀ-Ú\s]+[-–—:]\s*',
            
            # Entidades em Português
            'url': r'https?://\S+|www\.\S+',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
            'mention': r'@\w+',
            'hashtag': r'#\w+',
            'phone': r'\b(?:\+?55\s?)?(?:\(?\d{2}\)?[\s-]?)?(?:9\s?)?\d{4,5}[\s-]?\d{4}\b',
            'currency': r'R\$\s?\d+(?:[.,]\d+)*(?:\s*(?:milhões|bilhões|trilhões|mil|mil reais|reais))?|\b\d+(?:[.,]\d+)*\s*(?:reais|milhões de reais|bilhões de reais)\b',
            'date_textual': r'\b\d{1,2}\s+de\s+(?:janeiro|fevereiro|março|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)(?:\s+de\s+\d{2,4})?\b',
            'date_numeric': r'\b\d{1,2}[/\.-]\d{1,2}[/\.-]\d{2,4}\b',
            'name': r'\b[A-ZÀ-Ú][a-zà-ú]+(?:\s+(?:de|da|do|dos|das|e)\s+[A-ZÀ-Ú][a-zà-ú]+|\s+[A-ZÀ-Ú][a-zà-ú]+)+\b',
            'acronym_org': r'\b(?!(?:URL|EMAIL|MENCAO|HASHTAG|TELEFONE|VALOR_MONETARIO|DATA|NUMERO|NOME_PESSOA|ORGANIZACAO)\b)[A-ZÀ-Ú]{2,}\b',
            'number': r'\b\d+(?:[.,]\d+)*\b'
        }
        
        # Padrões editoriais e boilerplates específicos do Central dos Fatos
        self.editorial_patterns = [
            # Padrões entre parênteses e colchetes no início e fim (sem cruzar texto intermediário)
            r'^\s*[\(\[][^()\[\]]*[\)\]]\s*',
            r'\s*[\(\[][^()\[\]]*[\)\]]\s*$',
            
            # Chamadas editoriais com pontuação/prefixos em PT e EN
            r'^\s*(?:V[IÍ]DEO|AUDIO|ÁUDIO|PHOTOS?|FOTOS?|PICTURES?|IMAGENS?|WATCH|ASSISTA|LISTEN|OU[CÇ]A|READ|LEIA|LIVE|AO VIVO|EXCLUSIVE|EXCLUSIVO|BREAKING|URGENTE|PLANT[AÃ]O|[UÚ]LTIMA HORA|JUST IN)\s*[:\-–—]\s*',
            r'\s*[-–—:]\s*(?:V[IÍ]DEO|AUDIO|ÁUDIO|PHOTOS?|FOTOS?|PICTURES?|IMAGENS?|WATCH|ASSISTA|LISTEN|OU[CÇ]A|READ|LEIA|LIVE|AO VIVO|EXCLUSIVE|EXCLUSIVO|BREAKING|URGENTE|PLANT[AÃ]O|[UÚ]LTIMA HORA)\s*$',
            
            # Links internos e chamadas de mídia inline das agências
            r'\((?:veja|leia|confira|acesse)\s+aqui\)',
            r'\(Fontes?\s+\d+(?:\s+e\s+\d+)?\)',
            
            # Tags de checagem específicas nos textos/títulos
            r'#(?:boato|fato|fake|fatooufake|comprova)\b',
            
            # Cabeçalhos editoriais comuns nas agências de checagem
            r'^\s*SAIBA MAIS\s*',
            r'\s*SAIBA MAIS\s*$',
            r'^\s*Conte[uú]do verificado:\s*',
            r'^\s*Boato\s*[-–—:]\s*',
            r'^\s*(?:É\s+)?#(?:FATO|FAKE|boato|fato|fake)\b[:\s\-–—]*',
            
            # Rodapés e boilerplates específicos (Boatos.org, G1 Fato ou Fake, Aos Fatos, Comprova, Lupa, etc.)
            r'Ps\.?:\s*Esse artigo é uma sugestão de diversos leitores.*$',
            r'Se você quiser sugerir um tema ao Boatos\.org.*$',
            r'Jornalista e caçador de falcatruas na internet.*$',
            r'V[ií]deo:\s*Veja como identificar uma mensagem falsa.*$',
            r'VEJA outras checagens feitas pela equipe do FATO ou FAKE.*$',
            r'Adicione nosso n[uú]mero de Whats[Aa]pp:.*$',
            r'Refer[eê]ncias:\s*(?:\d+\..*|\n)+$',
            r'Fontes:\s*(?:\d+\..*|\n)+$',
            r'A checagem abaixo foi publicada pelo Projeto Comprova.*',
            r'A verifica[cç][aã]o foi realizada por uma equipe de jornalistas.*',
            r'O Projeto Comprova reuniu jornalistas.*',
            r'Falso,\s*para o Comprova,\s*é todo conte[uú]do.*',
            r'Enganoso,\s*para o Comprova,\s*é todo conte[uú]do.*',
            r'At[eé] \d+ de [a-zA-ZÀ-Úà-ú]+,\s*a postagem no (?:Facebook|Twitter|Instagram|TikTok).*$'
        ]
        
        # Termos específicos de chamadas editoriais
        self.editorial_words = [
            'breaking news', 'just in', 'ao vivo'
        ]
    
    def normalize_news(self, text: str, is_true_news: bool = False) -> str:
        if not isinstance(text, str):
            return ""
        
<<<<<<< HEAD
=======
        text = text.lstrip('\ufeff')
        
>>>>>>> 2323873 (feat: documentação, versão com 64 bits e output)
        # ETAPA 1: Remover prefixos de agências de notícias e autorias
        if is_true_news:
            text = re.sub(self.patterns['news_agency_prefix'], '', text, flags=re.IGNORECASE)
            text = re.sub(self.patterns['g1_author_prefix'], '', text, flags=re.IGNORECASE)
            text = re.sub(self.patterns['agency_header'], '', text, flags=re.IGNORECASE)
        
        # ETAPA 2: Remoção de traços editoriais, cabeçalhos e rodapés de checagem
        for pattern in self.editorial_patterns:
            text = re.sub(pattern, ' ', text, flags=re.IGNORECASE | re.MULTILINE)
        
        for word in self.editorial_words:
            text = re.sub(r'\b' + re.escape(word) + r'\b', '', text, flags=re.IGNORECASE)
        
        # ETAPA 3: Entidades e Normalização semântica
        text = re.sub(self.patterns['url'], ' URL ', text)
        text = re.sub(self.patterns['email'], ' EMAIL ', text)
        text = re.sub(self.patterns['mention'], ' MENCAO ', text)
        text = re.sub(self.patterns['hashtag'], ' HASHTAG ', text)
        text = re.sub(self.patterns['phone'], ' TELEFONE ', text)
        text = re.sub(self.patterns['currency'], ' VALOR_MONETARIO ', text, flags=re.IGNORECASE)
        text = re.sub(self.patterns['date_textual'], ' DATA ', text, flags=re.IGNORECASE)
        text = re.sub(self.patterns['date_numeric'], ' DATA ', text)
        text = re.sub(self.patterns['name'], ' NOME_PESSOA ', text)
        text = re.sub(self.patterns['acronym_org'], ' ORGANIZACAO ', text)
        text = re.sub(self.patterns['number'], ' NUMERO ', text)
        
        # ETAPA 4: Limpeza final
        text = re.sub(r'[^\w\s]', ' ', text)  # Remove pontuações restantes
        text = re.sub(r'\s+', ' ', text)      # Normaliza espaços múltiplos
        text = text.strip().lower()
        
        return text