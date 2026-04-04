"""Java interoperability bridge using JPype."""

from typing import Any, Dict, Optional, List
import json
from pathlib import Path


class JavaBridge:
    """Bridge for Python-Java interoperability."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Java bridge.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.java_home = config.get('java_interop', {}).get('java_home')
        self.classpath = config.get('java_interop', {}).get('classpath', '.')
        self.bridge_class = config.get('java_interop', {}).get('bridge_class')
        self.jvm_started = False
        self.jpype = None

    def start_jvm(self, *jvm_args) -> None:
        """
        Start the JVM.

        Args:
            jvm_args: Additional JVM arguments
        """
        try:
            import jpype
            self.jpype = jpype
        except ImportError:
            raise ImportError("JPype not installed. Install with: pip install jpype1")

        if not self.jpype.isJVMStarted():
            jvm_path = self.jpype.getDefaultJVMPath()

            args = [
                f'-Djava.class.path={self.classpath}',
                '-Xmx2g'  # Max heap size
            ]
            args.extend(jvm_args)

            self.jpype.startJVM(jvm_path, *args, convertStrings=True)
            self.jvm_started = True

    def stop_jvm(self) -> None:
        """Stop the JVM."""
        if self.jpype and self.jpype.isJVMStarted():
            self.jpype.shutdownJVM()
            self.jvm_started = False

    def call_java_method(self,
                         class_name: str,
                         method_name: str,
                         *args,
                         **kwargs) -> Any:
        """
        Call a Java method.

        Args:
            class_name: Fully qualified Java class name
            method_name: Method name
            args: Positional arguments
            kwargs: Keyword arguments (for static methods)

        Returns:
            Result from Java method
        """
        if not self.jvm_started:
            self.start_jvm()

        try:
            java_class = self.jpype.JClass(class_name)

            if hasattr(java_class, method_name):
                method = getattr(java_class, method_name)
                return method(*args)
            else:
                raise AttributeError(f"Method {method_name} not found in {class_name}")

        except Exception as e:
            raise RuntimeError(f"Error calling Java method: {e}")

    def export_embeddings_to_java(self,
                                   embeddings,
                                   output_path: str,
                                   format: str = 'binary') -> None:
        """
        Export embeddings in Java-compatible format.

        Args:
            embeddings: Embedding model
            output_path: Output file path
            format: Export format (binary, text, serialized)
        """
        import numpy as np

        vocab = embeddings.get_vocabulary()
        vectors = embeddings.vectors

        if format == 'binary':
            # Save in format compatible with Word2Vec Java implementations
            with open(output_path, 'wb') as f:
                # Header: vocab_size dimension
                header = f"{len(vocab)} {vectors.shape[1]}\n"
                f.write(header.encode('utf-8'))

                # Each word and vector
                for word, vector in zip(vocab, vectors):
                    f.write(word.encode('utf-8'))
                    f.write(b' ')
                    f.write(vector.tobytes())
                    f.write(b'\n')

        elif format == 'text':
            # Plain text format
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"{len(vocab)} {vectors.shape[1]}\n")

                for word, vector in zip(vocab, vectors):
                    vector_str = ' '.join(map(str, vector))
                    f.write(f"{word} {vector_str}\n")

        elif format == 'serialized':
            payload = {
                'vocab': vocab,
                'vectors': vectors.tolist()
            }
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(payload, f)

    def import_embeddings_from_java(self,
                                     input_path: str,
                                     format: str = 'binary'):
        """
        Import embeddings from Java format.

        Args:
            input_path: Input file path
            format: Import format (binary, text)

        Returns:
            Dictionary with vocab and vectors
        """
        import numpy as np

        vocab = []
        vectors = []

        if format == 'binary':
            with open(input_path, 'rb') as f:
                # Read header
                header = f.readline().decode('utf-8').strip()
                vocab_size, dimension = map(int, header.split())

                # Read words and vectors
                for _ in range(vocab_size):
                    word = []
                    while True:
                        char = f.read(1)
                        if char == b' ':
                            break
                        word.append(char)

                    word = b''.join(word).decode('utf-8')
                    vector = np.frombuffer(f.read(dimension * 4), dtype=np.float32)
                    f.read(1)  # Newline

                    vocab.append(word)
                    vectors.append(vector)

        elif format == 'text':
            with open(input_path, 'r', encoding='utf-8') as f:
                # Read header
                header = f.readline().strip()
                vocab_size, dimension = map(int, header.split())

                # Read words and vectors
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue

                    word = parts[0]
                    vector = np.array([float(x) for x in parts[1:]])

                    vocab.append(word)
                    vectors.append(vector)

        elif format == 'serialized':
            with open(input_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)
                vocab = payload.get('vocab', [])
                vectors = np.array(payload.get('vectors', []))

        return {
            'vocab': vocab,
            'vectors': np.array(vectors)
        }

    def call_java_tokenizer(self,
                            text: str,
                            tokenizer_class: Optional[str] = None) -> List[str]:
        """
        Call Java-based tokenizer.

        Args:
            text: Input text
            tokenizer_class: Java tokenizer class name

        Returns:
            List of tokens
        """
        if not tokenizer_class:
            tokenizer_class = self.bridge_class or "org.bhaashik.tokenizer.Tokenizer"

        return self.call_java_method(tokenizer_class, 'tokenize', text)

    def call_java_aligner(self,
                          source_sentence: List[str],
                          target_sentence: List[str],
                          aligner_class: Optional[str] = None) -> List[tuple]:
        """
        Call Java-based word aligner.

        Args:
            source_sentence: Source tokens
            target_sentence: Target tokens
            aligner_class: Java aligner class name

        Returns:
            List of alignment tuples
        """
        if not aligner_class:
            aligner_class = self.config.get('java_interop', {}).get('aligner_class',
                                                                     'org.bhaashik.aligner.Aligner')

        result = self.call_java_method(aligner_class, 'align',
                                       source_sentence, target_sentence)

        # Convert Java result to Python tuples
        return [(int(a[0]), int(a[1])) for a in result]

    def __enter__(self):
        """Context manager entry."""
        self.start_jvm()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop_jvm()
