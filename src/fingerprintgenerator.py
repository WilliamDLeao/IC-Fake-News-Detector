import time
import hashlib
import os
import numpy as np

class FingerprintGenerator:
    def __init__(self, hash_sizes=[64], output_dir="outputs/fingerprints"):
        self.hash_sizes = hash_sizes
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_simhash_vector(self, code: str, bits: int = 64) -> np.ndarray:
        """
        Gera a assinatura binária da SimHash como um vetor NumPy (ex: [1.0, 0.0, 1.0, ...]).
        """
        if not code or not isinstance(code, str):
            return np.zeros(bits, dtype=np.float32)
            
        tokens = self._tokenize(code)
        if not tokens:
            return np.zeros(bits, dtype=np.float32)
            
        vector = [0] * bits
        for token in tokens:
            hash_bits = self._hash_token_to_bits(token, bits)
            for i in range(bits):
                vector[i] += 1 if hash_bits[i] == '1' else -1

        return np.array([1.0 if v > 0 else 0.0 for v in vector], dtype=np.float32)

    def generate_simhash_matrix(self, texts: list, bits: int = 64) -> np.ndarray:
        """
        Gera uma matriz NumPy com as assinaturas binárias de múltiplos textos (shape: [N, bits]).
        """
        return np.array([self.generate_simhash_vector(text, bits) for text in texts], dtype=np.float32)

    def generate_simhash(self, code, bits):
        tokens = self._tokenize(code)
        vector = [0] * bits

        for token in tokens:
            hash_bits = self._hash_token_to_bits(token, bits)
            for i in range(bits):
                vector[i] += 1 if hash_bits[i] == '1' else -1

        final_bits = ''.join(['1' if v > 0 else '0' for v in vector])
        return int(final_bits, 2)

    def _tokenize(self, code):
        n = 4  # n-gramas de 4 caracteres
        return [code[i:i+n] for i in range(len(code)-n+1)]

    def _hash_token_to_bits(self, token, bits):
        combined_hash = b''
        i = 0
        while len(combined_hash) * 8 < bits:
            h = hashlib.sha512((token + str(i)).encode('utf-8')).digest()
            combined_hash += h
            i += 1

        binary = ''.join(f'{byte:08b}' for byte in combined_hash)
        return binary[:bits]

    def hamming_distance(self, hash1, hash2):
        return bin(hash1 ^ hash2).count("1")

    def generate_and_compare(self, code_true, code_fake, project_name="proj"):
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

            # Salvar em arquivo
            safe_name = project_name.replace("/", "_")
            output_path = os.path.join(self.output_dir, f"{safe_name}_fp_{bits}.txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"gerar fingerprint - texto true : {bin(hash_true)}\n")
                f.write(f"gerar fingerprint - texto fake : {bin(hash_fake)}\n")
                f.write(f"Distância Hamming : {distance}\n")
                f.write(f"Tempo de execução : {exec_time:.4f} segundos\n")