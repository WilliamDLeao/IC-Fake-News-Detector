import time
import hashlib
import os
from collections import Counter
import numpy as np

class FingerprintGenerator:
    """
    Gerador de fingerprints textuais utilizando o algoritmo SimHash.
    Converte textos normalizados em assinaturas binárias de tamanho fixo (ex: 512 bits ou 64 bits),
    preservando propriedades de similaridade estrutural e lexical via Distância de Hamming.
    """
    def __init__(self, hash_sizes=None, output_dir="outputs/fingerprints"):
        if hash_sizes is None:
            self.hash_sizes = [512]
        else:
            self.hash_sizes = hash_sizes
        self.output_dir = output_dir
        # Cache de bits por (token, bits) para evitar recomputar SHA-512 em n-gramas repetidos.
        self._token_bit_cache = {}
        os.makedirs(self.output_dir, exist_ok=True)

    def _token_bits(self, token: str, bits: int) -> np.ndarray:
        """Retorna os bits do token como vetor uint8 (0/1), usando cache global."""
        cache_key = (token, bits)
        cached = self._token_bit_cache.get(cache_key)
        if cached is not None:
            return cached

        nbytes = (bits + 7) // 8
        combined_hash = b''
        i = 0
        while len(combined_hash) < nbytes:
            combined_hash += hashlib.sha512((token + str(i)).encode('utf-8')).digest()
            i += 1

        raw = np.frombuffer(combined_hash[:nbytes], dtype=np.uint8)
        cached = np.unpackbits(raw)[:bits]
        self._token_bit_cache[cache_key] = cached
        return cached

    def generate_simhash_vector(self, code: str, bits: int = 512) -> np.ndarray:
        """
        Gera a assinatura binária da SimHash como um vetor NumPy 1D (ex: [1.0, 0.0, 1.0, ...]).
        Implementação vetorizada: acumula os pesos (+1/-1) por token e aplica o limiar final.
        """
        if not code or not isinstance(code, str):
            return np.zeros(bits, dtype=np.float32)

        tokens = self._tokenize(code)
        if not tokens:
            return np.zeros(bits, dtype=np.float32)

        weighted_sum = np.zeros(bits, dtype=np.int64)
        for token, count in Counter(tokens).items():
            token_bits = self._token_bits(token, bits).astype(np.int64)
            weighted_sum += count * (2 * token_bits - 1)

        return (weighted_sum > 0).astype(np.float32)

    def generate_simhash_matrix(self, texts: list, bits: int = 512) -> np.ndarray:
        """
        Gera uma matriz NumPy com as assinaturas binárias de múltiplos textos (shape: [N, bits]).
        """
        total = len(texts)
        if total == 0:
            return np.empty((0, bits), dtype=np.float32)

        results = []
        step = max(500, total // 5)
        for i, text in enumerate(texts):
            results.append(self.generate_simhash_vector(text, bits))
            if (i + 1) % step == 0 or (i + 1) == total:
                print(f"   ⏳ SimHash: {i + 1}/{total} assinaturas geradas ({(i + 1) / total * 100:.1f}%)")

        return np.array(results, dtype=np.float32)

    def generate_simhash(self, code: str, bits: int = 512) -> int:
        """
        Gera a assinatura SimHash compactada como um inteiro de tamanho fixo em bits.
        """
        if not code or not isinstance(code, str):
            return 0
        tokens = self._tokenize(code)
        if not tokens:
            return 0
        vector = [0] * bits

        for token in tokens:
            hash_bits = self._hash_token_to_bits(token, bits)
            for i in range(bits):
                vector[i] += 1 if hash_bits[i] == '1' else -1

        final_bits = ''.join(['1' if v > 0 else '0' for v in vector])
        return int(final_bits, 2)

    def _tokenize(self, code: str):
        n = 4  # n-gramas de 4 caracteres
        if len(code) < n:
            return [code]
        return [code[i:i+n] for i in range(len(code)-n+1)]

    def _hash_token_to_bits(self, token: str, bits: int):
        combined_hash = b''
        i = 0
        while len(combined_hash) * 8 < bits:
            h = hashlib.sha512((token + str(i)).encode('utf-8')).digest()
            combined_hash += h
            i += 1

        binary = ''.join(f'{byte:08b}' for byte in combined_hash)
        return binary[:bits]

    def hamming_distance(self, hash1: int, hash2: int) -> int:
        """Calcula a Distância de Hamming absoluta entre dois inteiros."""
        return bin(hash1 ^ hash2).count("1")

    def normalized_hamming_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calcula a Distância de Hamming normalizada (0.0 a 1.0) entre dois vetores binários."""
        return float(np.mean(vec1 != vec2))

    def generate_and_compare(self, code_true: str, code_fake: str, project_name: str = "proj"):
        print(f"\n=== Projeto {project_name} ===")
        for bits in self.hash_sizes:
            start = time.time()

            hash_true = self.generate_simhash(code_true, bits)
            hash_fake = self.generate_simhash(code_fake, bits)
            distance = self.hamming_distance(hash_true, hash_fake)

            end = time.time()
            exec_time = end - start

            print(f"[{bits} bits]")
            print(f"Distância Hamming: {distance}")
            print(f"Tempo de execução: {exec_time:.4f} segundos\n")

            safe_name = project_name.replace("/", "_")
            output_path = os.path.join(self.output_dir, f"{safe_name}_fp_{bits}.txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"gerar fingerprint - texto true : {bin(hash_true)}\n")
                f.write(f"gerar fingerprint - texto fake : {bin(hash_fake)}\n")
                f.write(f"Distância Hamming : {distance}\n")
                f.write(f"Tempo de execução : {exec_time:.4f} segundos\n")
