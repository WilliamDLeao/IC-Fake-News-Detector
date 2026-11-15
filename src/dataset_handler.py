import os
import re
import csv
import hashlib
import numpy as np
from collections import defaultdict
from sklearn.model_selection import StratifiedGroupKFold
from constant import PORCENTAGEM_ANALISADA, TAU_HAMMING_THRESHOLD

class DatasetHandler:
    """
    Gerenciador de dados com foco em prevenção rigorosa de Data Leakage:
    1. Deduplicação exata (por hash do texto normalizado);
    2. Agrupamento por similaridade (Near-duplicate clustering via SimHash Hamming distance);
    3. Agrupamento de pares alinhados do Fake.br (o par fake/true nunca é separado);
    4. Divisão Estratificada por Grupos (Stratified Group Split), garantindo vazamento ZERO entre treino e teste;
    5. Carregamento e preparação do dataset Out-of-Domain (Central dos Fatos) para validação externa.
    """

    @staticmethod
    def normalize_sample_frac(frac: float) -> float:
        if frac is None:
            return 1.0
        if frac > 1.0:
            frac = frac / 100.0
        return max(0.0, min(1.0, float(frac)))

    @classmethod
    def load_fake_br_corpus(cls, data_dir: str, sample_frac: float = PORCENTAGEM_ANALISADA, random_state: int = 42):
        fake_dir = os.path.join(data_dir, "fake")
        true_dir = os.path.join(data_dir, "true")

        if not os.path.isdir(fake_dir) or not os.path.isdir(true_dir):
            return []

        def extract_id(filename):
            base = os.path.splitext(filename)[0]
            return int(base) if base.isdigit() else base

        fake_files = sorted([f for f in os.listdir(fake_dir) if f.endswith(".txt")], key=extract_id)
        true_files = sorted([f for f in os.listdir(true_dir) if f.endswith(".txt")], key=extract_id)

        samples = []
        # Carrega Fake News (classe 1)
        for f in fake_files:
            path = os.path.join(fake_dir, f)
            try:
                with open(path, "r", encoding="utf-8-sig", errors="replace") as file:
                    content = file.read().strip()
                    if content:
                        pair_id = f"fakebr:{extract_id(f)}"
                        samples.append({
                            'text': content,
                            'label': 1,
                            'pair_id': pair_id,
                            'source': 'fake.br',
                            'source_file': f"fake/{f}"
                        })
            except Exception as e:
                print(f"⚠️ Erro ao ler {path}: {e}")

        # Carrega True News (classe 0)
        for f in true_files:
            path = os.path.join(true_dir, f)
            try:
                with open(path, "r", encoding="utf-8-sig", errors="replace") as file:
                    content = file.read().strip()
                    if content:
                        pair_id = f"fakebr:{extract_id(f)}"
                        samples.append({
                            'text': content,
                            'label': 0,
                            'pair_id': pair_id,
                            'source': 'fake.br',
                            'source_file': f"true/{f}"
                        })
            except Exception as e:
                print(f"⚠️ Erro ao ler {path}: {e}")

        # Amostragem se sample_frac < 1.0 (mantendo pares alinhados)
        frac = cls.normalize_sample_frac(sample_frac)
        if frac < 1.0 and len(samples) > 0:
            # Agrupa por pair_id para não quebrar alinhamento na amostragem
            pair_map = defaultdict(list)
            for s in samples:
                pair_map[s['pair_id']].append(s)

            pair_ids = sorted(list(pair_map.keys()))
            rng = np.random.RandomState(random_state)
            k_pairs = max(1, int(round(len(pair_ids) * frac)))
            selected_pairs = set(rng.choice(pair_ids, size=k_pairs, replace=False))

            samples = [s for s in samples if s['pair_id'] in selected_pairs]

        print(f"📄 Fake.br carregado: {len(samples)} notícias ({sum(1 for s in samples if s['label'] == 1)} Fake, {sum(1 for s in samples if s['label'] == 0)} Real)")
        return samples

    @classmethod
    def load_fake_recogna_corpus(
        cls,
        csv_path: str,
        max_samples_per_class: int = None,
        min_text_length: int = 30,
        random_state: int = 42,
    ):
        """
        Carrega o corpus FakeRecogna (CSV) para treino In-Domain combinado com o Fake.br.

        Particularidades tratadas explicitamente:
        1. O arquivo é UTF-8 **com BOM** (requer `utf-8-sig`); ler como UTF-8 puro corrompe
           os acentos e cria tokens artificiais;
        2. A convenção de rótulos é INVERSA à do projeto: no FakeRecogna `Classe=0` é
           fake/boato e `Classe=1` é notícia real. O rótulo é invertido para o padrão
           interno (1 = fake, 0 = real);
        3. Apenas conteúdo textual é usado. `URL`, `Autor`, `Categoria` e `Data` são
           descartados para não reintroduzir viés de veículo/fonte;
        4. Título, subtítulo e notícia são concatenados e higienizados depois pelo
           `NewsNormalizer` (label-blind), que remove marcadores de veredito
           (ex.: "#boato", "Boato –", "isso é falso") e nomes de veículos;
        5. `max_samples_per_class` permite equilibrar a contribuição das fontes, evitando
           que o FakeRecogna (11.902 linhas) domine o Fake.br (7.200) no treino.
        """
        if not os.path.exists(csv_path):
            print(f"⚠️ Dataset FakeRecogna não encontrado: {csv_path}")
            return []

        records = []
        invalid_rows = 0
        with open(csv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                print(f"⚠️ Cabeçalho inválido no FakeRecogna: {csv_path}")
                return []

            for row_index, row in enumerate(reader):
                classe = str(row.get("Classe", "")).strip()
                if classe not in {"0", "1"}:
                    invalid_rows += 1
                    continue

                # Classe 0 = fake/boato; Classe 1 = real. Inverte para o padrão do projeto.
                label = 0 if classe == "1" else 1

                parts = []
                for field in ("Titulo", "Subtitulo", "Noticia"):
                    value = row.get(field) or ""
                    value = re.sub(r"\s+", " ", value).strip()
                    if value:
                        parts.append(value)
                text = " ".join(parts).strip()

                if len(text) < min_text_length:
                    invalid_rows += 1
                    continue

                records.append({
                    "text": text,
                    "label": label,
                    "pair_id": f"fakerecogna:{row_index}",
                    "source": "fakerecogna",
                    "source_file": os.path.basename(csv_path),
                })

        if max_samples_per_class is not None and max_samples_per_class > 0:
            rng = np.random.RandomState(random_state)
            balanced = []
            for label in (0, 1):
                class_indices = [i for i, r in enumerate(records) if r["label"] == label]
                if len(class_indices) > max_samples_per_class:
                    chosen = rng.choice(class_indices, size=max_samples_per_class, replace=False)
                    class_indices = sorted(chosen.tolist())
                balanced.extend(records[i] for i in class_indices)
            records = balanced

        fake_count = sum(1 for r in records if r["label"] == 1)
        real_count = sum(1 for r in records if r["label"] == 0)
        skipped = f"; {invalid_rows} linhas inválidas ignoradas" if invalid_rows else ""
        print(
            f"📄 FakeRecogna carregado: {len(records)} notícias "
            f"({fake_count} Fake, {real_count} Real){skipped}"
        )
        return records

    @classmethod
    def deduplicate_and_group(
        cls,
        samples: list,
        normalized_texts: list,
        simhash_features: np.ndarray = None,
        tau_hamming: float = TAU_HAMMING_THRESHOLD
    ):
        """
        Executa:
        1. Deduplicação exata por texto normalizado (hash SHA-256);
        2. Agrupamento por quase-duplicatas (via distância de Hamming normalizada <= tau_hamming);
        3. Agrupamento com o par alinhado original (pair_id).
        
        Garante que notícias quase-duplicadas ou republicadas recebam o mesmo group_id.
        """
        n = len(samples)
        if n == 0:
            empty_simhash = np.empty((0, 0), dtype=np.float32)
            return [], [], empty_simhash, np.array([], dtype=int)

        # 1. Deduplicação exata dentro da mesma classe
        seen_hashes = {}
        unique_indices = []
        num_exact_duplicates = 0

        for i, (sample, norm_text) in enumerate(zip(samples, normalized_texts)):
            text_hash = hashlib.sha256(norm_text.encode('utf-8')).hexdigest()
            key = (sample['label'], text_hash)
            if key in seen_hashes:
                num_exact_duplicates += 1
            else:
                seen_hashes[key] = i
                unique_indices.append(i)

        if num_exact_duplicates > 0:
            print(f"🧹 Deduplicação exata: {num_exact_duplicates} notícias duplicadas idênticas removidas.")
        else:
            print("✅ Nenhuma duplicata exata encontrada na base.")

        filtered_samples = [samples[i] for i in unique_indices]
        filtered_norm_texts = [normalized_texts[i] for i in unique_indices]
        filtered_simhash = simhash_features[unique_indices] if simhash_features is not None else None

        # 2. Estrutura Union-Find (Disjoint Set) para agrupamento de componentes conexas
        m = len(filtered_samples)
        parent = list(range(m))

        def find(i):
            if parent[i] == i:
                return i
            parent[i] = find(parent[i])
            return parent[i]

        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j

        # Agrupa pares alinhados pelo pair_id
        pair_to_indices = defaultdict(list)
        for idx, s in enumerate(filtered_samples):
            pair_to_indices[s['pair_id']].append(idx)

        for indices in pair_to_indices.values():
            for idx in indices[1:]:
                union(indices[0], idx)

        # Agrupa quase-duplicatas usando SimHash.
        # Empacota os bits em bytes e usa tabela de popcount para acelerar a Distância de Hamming.
        near_duplicates_found = 0
        if filtered_simhash is not None and m > 1:
            bits = filtered_simhash.shape[1]
            max_diff_bits = int(np.floor(tau_hamming * bits))

            packed = np.packbits((filtered_simhash > 0.5).astype(np.uint8), axis=1)
            popcount_table = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)

            for global_i in range(m - 1):
                xor = np.bitwise_xor(packed[global_i + 1:], packed[global_i])
                distances = popcount_table[xor].sum(axis=1)
                match_indices = np.where(distances <= max_diff_bits)[0] + (global_i + 1)
                for global_j in match_indices:
                    if find(global_i) != find(global_j):
                        union(global_i, global_j)
                        near_duplicates_found += 1

        print(f"🔗 Agrupamento por similaridade SimHash: {near_duplicates_found} pares de quase-duplicatas agrupados no mesmo cluster.")

        # Atribui group_id final a cada amostra
        group_ids = [find(i) for i in range(m)]
        # Reindexa group_ids de 0 a K-1
        unique_groups = {gid: idx for idx, gid in enumerate(set(group_ids))}
        final_group_ids = np.array([unique_groups[gid] for gid in group_ids], dtype=int)

        print(f"📊 Total de grupos conexos únicos formados: {len(unique_groups)} grupos para {m} notícias.")
        return filtered_samples, filtered_norm_texts, filtered_simhash, final_group_ids

    @classmethod
    def split_stratified_group(
        cls,
        samples: list,
        group_ids: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42,
        source_ids: np.ndarray = None,
    ):
        """
        Realiza a partição treino/teste respeitando integralmente os grupos (pares e quase-duplicatas).
        Garante que NENHUM grupo seja compartilhado entre treino e teste.

        Quando `source_ids` é fornecido, a estratificação passa a ser por (rótulo, fonte),
        garantindo que TODAS as fontes (Fake.br e FakeRecogna) apareçam em treino E teste
        nas duas classes. Sem isso, uma fonte poderia cair inteira em um dos lados e o
        desempenho medido refletiria a fonte, não a veracidade.
        """
        y = np.array([s['label'] for s in samples], dtype=int)
        n_splits = int(round(1.0 / test_size))
        train_idx, test_idx = cls._split_indices(
            y, group_ids, n_splits=n_splits, random_state=random_state, source_ids=source_ids
        )

        train_groups = set(group_ids[train_idx])
        test_groups = set(group_ids[test_idx])
        leakage = train_groups.intersection(test_groups)
        
        if len(leakage) > 0:
            raise RuntimeError(f"🚨 ERRO CRÍTICO: Vazamento de grupos detectado! {len(leakage)} grupos em treino e teste.")

        print(f"\n🔒 DIVISÃO SEM VAZAMENTO (Stratified Group Split):")
        print(f"   - Amostras de Treino: {len(train_idx)} ({sum(y[train_idx] == 1)} Fake / {sum(y[train_idx] == 0)} Real)")
        print(f"   - Amostras de Teste:  {len(test_idx)} ({sum(y[test_idx] == 1)} Fake / {sum(y[test_idx] == 0)} Real)")
        print(f"   - Grupos em Treino:   {len(train_groups)}")
        print(f"   - Grupos em Teste:    {len(test_groups)}")
        print(f"   - Sobreposição de Grupos (Leakage): {len(leakage)} (0.0% - NENHUM vazamento)")

        if source_ids is not None:
            source_ids = np.asarray(source_ids)
            for source in sorted(set(source_ids.tolist())):
                source_mask_train = source_ids[train_idx] == source
                source_mask_test = source_ids[test_idx] == source
                print(
                    f"   - Fonte '{source}': treino {int(source_mask_train.sum())} "
                    f"({sum(y[train_idx][source_mask_train] == 1)} Fake / "
                    f"{sum(y[train_idx][source_mask_train] == 0)} Real) | "
                    f"teste {int(source_mask_test.sum())} "
                    f"({sum(y[test_idx][source_mask_test] == 1)} Fake / "
                    f"{sum(y[test_idx][source_mask_test] == 0)} Real)"
                )

        return train_idx, test_idx

    @staticmethod
    def _split_indices(y, group_ids, n_splits, random_state, source_ids=None):
        if source_ids is None:
            strata = y
        else:
            source_ids = np.asarray(source_ids)
            source_codes = {s: i for i, s in enumerate(sorted(set(source_ids.tolist())))}
            codes = np.array([source_codes[s] for s in source_ids], dtype=int)
            strata = y * len(source_codes) + codes

        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return next(sgkf.split(X=np.zeros(len(y)), y=strata, groups=group_ids))

    @classmethod
    def load_out_of_domain_dataset(
        cls,
        csv_path: str,
        max_samples: int = None,
        balance_classes: bool = True,
        random_state: int = 42,
        strict_labels: bool = True,
    ):
        """
        Carrega notícias de checagem do repositório Central dos Fatos para avaliação Out-of-Domain (OOD).

        Como o corpus é fortemente desbalanceado (~97% de checagens de desinformação), a avaliação
        OOD é feita por padrão com amostragem balanceada por classe. Caso contrário, a acurácia bruta
        seria dominada pela classe majoritária e não mediria generalização de forma justa.

        `strict_labels=True` descarta ratings ambíguos/desconhecidos (ex.: "de olho",
        "impreciso"), evitando que eles sejam silenciosamente rotulados como fake.
        """
        if not os.path.exists(csv_path):
            print(f"⚠️ Arquivo OOD não encontrado: {csv_path}")
            return [], np.array([])

        fake_terms = ['falso', 'boato', 'fake', 'enganoso', 'distorcido', 'fora de contexto', 'inverídico']
        real_terms = ['verdadeiro', 'comprovado', 'fato', 'verdade']

        records = []
        unknown_labels = 0
        with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                title = row.get('title', '').strip()
                text_content = row.get('text_news', '').strip()
                combined = f"{title} {text_content}".strip()
                if not combined or len(combined) < 30:
                    continue

                rating = str(row.get('rating', '')).lower()
                # 1 = Fake / Enganoso / Boato; 0 = Fato / Verdadeiro
                if any(term in rating for term in fake_terms):
                    label = 1
                elif any(term in rating for term in real_terms):
                    label = 0
                elif strict_labels:
                    unknown_labels += 1
                    continue
                else:
                    label = 1

                records.append({
                    'text': combined,
                    'label': label,
                    'source': row.get('source_name', 'CentralDeFatos'),
                    'date': row.get('publication_date', '')
                })

        rng = np.random.RandomState(random_state)
        total_before = len(records)

        if balance_classes:
            fake_records = [r for r in records if r['label'] == 1]
            real_records = [r for r in records if r['label'] == 0]
            n_per_class = min(len(fake_records), len(real_records))
            if max_samples:
                n_per_class = min(n_per_class, max_samples)
            if n_per_class == 0:
                print("⚠️ Dataset OOD sem as duas classes após o mapeamento de ratings.")
                return [], np.array([], dtype=int)

            sel_fake = rng.choice(len(fake_records), size=n_per_class, replace=False)
            sel_real = rng.choice(len(real_records), size=n_per_class, replace=False)
            records = [fake_records[i] for i in sel_fake] + [real_records[i] for i in sel_real]
            rng.shuffle(records)
        elif max_samples and len(records) > max_samples:
            selected_idx = rng.choice(len(records), size=max_samples, replace=False)
            records = [records[i] for i in selected_idx]

        texts = [r['text'] for r in records]
        labels = np.array([r['label'] for r in records], dtype=int)
        skipped = f"; {unknown_labels} rótulos ambíguos ignorados" if unknown_labels else ""
        print(
            f"🌐 Dataset Out-of-Domain (Central dos Fatos) carregado: {len(texts)} amostras "
            f"({np.sum(labels == 1)} Fake, {np.sum(labels == 0)} Real) "
            f"[{total_before} disponíveis; amostragem {'balanceada' if balance_classes else 'original'}{skipped}]"
        )
        return texts, labels
