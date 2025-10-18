"""
Example of Java integration using JPype.

This example demonstrates:
1. Starting JVM
2. Calling Java methods
3. Exporting embeddings for Java
4. Using Java tokenizers/aligners
"""

from bilingual_embeddings import Config
from bilingual_embeddings.interop.java_bridge import JavaBridge
from bilingual_embeddings.models.word2vec import Word2VecEmbedding


def main():
    """Demonstrate Java integration."""

    print("=" * 80)
    print("BilingualEmbeddings - Java Integration Example")
    print("=" * 80)

    # Create configuration
    config = Config()
    config.set('java_interop.java_home', None)  # Use default
    config.set('java_interop.classpath', './java/lib/*')  # Adjust to your classpath

    # Create Java bridge
    bridge = JavaBridge(config.config)

    try:
        # Start JVM
        print("\nStarting JVM...")
        bridge.start_jvm()
        print("JVM started successfully!")

        # Example 1: Call Java method (if you have a Java class)
        # Uncomment and adjust to your actual Java classes
        """
        print("\nCalling Java tokenizer...")
        text = "This is a sample text to tokenize"
        tokens = bridge.call_java_tokenizer(
            text,
            tokenizer_class='org.bhaashik.tokenizer.Tokenizer'
        )
        print(f"Tokens: {tokens}")
        """

        # Example 2: Export embeddings for Java
        print("\nExporting embeddings for Java...")

        # Train a simple embedding (or load existing one)
        sample_corpus = [
            ['this', 'is', 'a', 'test'],
            ['another', 'test', 'sentence'],
            ['embedding', 'example']
        ]

        embedding_config = {
            'embedding': {
                'dimension': 50,
                'window': 2,
                'min_count': 1
            }
        }

        embedding = Word2VecEmbedding(embedding_config)
        embedding.train(sample_corpus)

        # Export in Java-compatible format
        bridge.export_embeddings_to_java(
            embedding,
            './output/embeddings_for_java.txt',
            format='text'
        )
        print("Embeddings exported to: ./output/embeddings_for_java.txt")

        # Example 3: Import embeddings from Java format
        print("\nImporting embeddings from Java format...")
        imported = bridge.import_embeddings_from_java(
            './output/embeddings_for_java.txt',
            format='text'
        )
        print(f"Imported vocabulary size: {len(imported['vocab'])}")
        print(f"Embedding dimension: {imported['vectors'].shape[1]}")

        print("\nJava integration examples completed!")

    except ImportError as e:
        print(f"\nError: {e}")
        print("\nJPype is required for Java integration.")
        print("Install with: pip install jpype1")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Stop JVM
        if bridge.jvm_started:
            print("\nStopping JVM...")
            bridge.stop_jvm()
            print("JVM stopped.")


if __name__ == '__main__':
    main()
