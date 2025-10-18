"""
Example of setting up Django integration.

This script generates Django app structure and exports data
for use in a Django web application.
"""

from bilingual_embeddings import Config
from bilingual_embeddings.interop.django_api import DjangoAPI
from bilingual_embeddings.models.word2vec import Word2VecEmbedding
from pathlib import Path


def main():
    """Setup Django integration."""

    print("=" * 80)
    print("BilingualEmbeddings - Django Integration Setup")
    print("=" * 80)

    # Create configuration
    config = Config()
    config.set('django_api.export_format', 'json')
    config.set('django_api.host', 'localhost')
    config.set('django_api.port', 8000)

    # Create Django API handler
    django_api = DjangoAPI(config.config)

    # Create sample embeddings (in practice, load your trained embeddings)
    print("\nCreating sample embeddings...")

    source_corpus = [
        ['hello', 'world'],
        ['machine', 'learning'],
        ['natural', 'language', 'processing']
    ]

    target_corpus = [
        ['नमस्ते', 'दुनिया'],
        ['मशीन', 'लर्निंग'],
        ['प्राकृतिक', 'भाषा', 'प्रसंस्करण']
    ]

    embedding_config = {
        'embedding': {
            'dimension': 50,
            'window': 2,
            'min_count': 1
        }
    }

    source_embedding = Word2VecEmbedding(embedding_config)
    source_embedding.train(source_corpus)

    target_embedding = Word2VecEmbedding(embedding_config)
    target_embedding.train(target_corpus)

    # Export embeddings for Django
    print("\nExporting embeddings for Django...")
    output_dir = './output/django_app/data/embeddings'

    paths = django_api.export_embeddings(
        source_embedding,
        target_embedding,
        output_dir
    )

    print("Exported files:")
    for name, path in paths.items():
        print(f"  {name}: {path}")

    # Export sample dictionary
    print("\nExporting sample dictionary...")
    sample_dict = {
        'hello': [('नमस्ते', 0.95), ('हैलो', 0.85)],
        'world': [('दुनिया', 0.92), ('विश्व', 0.88)],
        'machine': [('मशीन', 0.90)],
    }

    django_api.export_dictionary(
        sample_dict,
        str(Path(output_dir).parent / 'dictionary.json')
    )
    print(f"Dictionary exported to: {Path(output_dir).parent / 'dictionary.json'}")

    # Generate Django app structure
    print("\nGenerating Django app structure...")
    app_dir = './output/django_app'

    django_api.generate_django_app(app_dir)

    print("\n" + "=" * 80)
    print("Django integration setup complete!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Copy the generated app to your Django project")
    print("2. Add 'bilingual_embeddings_api' to INSTALLED_APPS in settings.py")
    print("3. Include URLs in your project's urls.py:")
    print("   path('api/embeddings/', include('bilingual_embeddings_api.urls'))")
    print("4. Run migrations: python manage.py migrate")
    print("5. Start server: python manage.py runserver")
    print("\nAPI Endpoints:")
    print("  GET  /api/embeddings/translate/?word=<word>&top_k=10")
    print("  GET  /api/embeddings/similar/?word=<word>&language=source")
    print("  GET  /api/embeddings/vocabulary/?language=source&limit=1000")
    print("  POST /api/embeddings/batch-translate/")


if __name__ == '__main__':
    main()
