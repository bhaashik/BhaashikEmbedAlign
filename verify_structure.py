#!/usr/bin/env python3
"""
Quick verification script to check the project structure.
This script doesn't require external dependencies.
"""

import os
import sys

def check_file_exists(filepath, description):
    """Check if a file exists and report."""
    if os.path.exists(filepath):
        print(f"✓ {description}: {filepath}")
        return True
    else:
        print(f"✗ {description}: {filepath} NOT FOUND")
        return False

def check_directory_exists(dirpath, description):
    """Check if a directory exists and report."""
    if os.path.isdir(dirpath):
        print(f"✓ {description}: {dirpath}")
        return True
    else:
        print(f"✗ {description}: {dirpath} NOT FOUND")
        return False

def verify_structure():
    """Verify project structure."""
    print("=" * 70)
    print("BilingualEmbeddings Project Structure Verification")
    print("=" * 70)
    
    base_dir = "/home/runner/work/BilingualEmbeddings/BilingualEmbeddings"
    
    all_good = True
    
    # Check core files
    print("\n📁 Core Files:")
    all_good &= check_file_exists(f"{base_dir}/README.md", "README")
    all_good &= check_file_exists(f"{base_dir}/LICENSE", "LICENSE")
    all_good &= check_file_exists(f"{base_dir}/requirements.txt", "Requirements")
    all_good &= check_file_exists(f"{base_dir}/setup.py", "Setup script")
    all_good &= check_file_exists(f"{base_dir}/.gitignore", "Gitignore")
    
    # Check directories
    print("\n📁 Directories:")
    all_good &= check_directory_exists(f"{base_dir}/src", "Source directory")
    all_good &= check_directory_exists(f"{base_dir}/src/bilingual_embeddings", "Package directory")
    all_good &= check_directory_exists(f"{base_dir}/tests", "Tests directory")
    all_good &= check_directory_exists(f"{base_dir}/examples", "Examples directory")
    all_good &= check_directory_exists(f"{base_dir}/docs", "Documentation directory")
    all_good &= check_directory_exists(f"{base_dir}/data", "Data directory")
    
    # Check source modules
    print("\n📁 Source Modules:")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/__init__.py", "Package init")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/embeddings.py", "Embeddings module")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/alignment.py", "Alignment module")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/dictionary.py", "Dictionary module")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/wordnet.py", "WordNet module")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/corpus.py", "Corpus module")
    all_good &= check_file_exists(f"{base_dir}/src/bilingual_embeddings/cli.py", "CLI module")
    
    # Check tests
    print("\n📁 Test Files:")
    all_good &= check_file_exists(f"{base_dir}/tests/__init__.py", "Tests init")
    all_good &= check_file_exists(f"{base_dir}/tests/test_embeddings.py", "Embeddings tests")
    all_good &= check_file_exists(f"{base_dir}/tests/test_alignment.py", "Alignment tests")
    all_good &= check_file_exists(f"{base_dir}/tests/test_dictionary.py", "Dictionary tests")
    all_good &= check_file_exists(f"{base_dir}/tests/test_corpus.py", "Corpus tests")
    
    # Check examples
    print("\n📁 Example Files:")
    all_good &= check_file_exists(f"{base_dir}/examples/basic_usage.py", "Basic usage example")
    
    # Check documentation
    print("\n📁 Documentation Files:")
    all_good &= check_file_exists(f"{base_dir}/docs/USAGE.md", "Usage guide")
    
    # Check sample data
    print("\n📁 Sample Data Files:")
    all_good &= check_file_exists(f"{base_dir}/data/sample_en.txt", "English sample data")
    all_good &= check_file_exists(f"{base_dir}/data/sample_es.txt", "Spanish sample data")
    
    # Summary
    print("\n" + "=" * 70)
    if all_good:
        print("✓ All checks passed! Project structure is complete.")
        print("\n📝 Next steps:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Install package: pip install -e .")
        print("   3. Run tests: python -m unittest discover tests")
        print("   4. Try examples: python examples/basic_usage.py")
        print("   5. Use CLI: bilingual-embeddings --help")
    else:
        print("✗ Some checks failed. Please review the output above.")
    print("=" * 70)
    
    return all_good

def check_module_imports():
    """Try to check if modules can be imported (without dependencies)."""
    print("\n" + "=" * 70)
    print("Module Import Check (Structure Only)")
    print("=" * 70)
    
    # Add source to path
    sys.path.insert(0, "/home/runner/work/BilingualEmbeddings/BilingualEmbeddings/src")
    
    modules_to_check = [
        "bilingual_embeddings.corpus",  # Has fewer dependencies
    ]
    
    print("\n📦 Checking module structure (not functionality)...")
    for module_name in modules_to_check:
        try:
            # Try to parse the module without importing dependencies
            module_file = module_name.replace(".", "/") + ".py"
            module_path = f"/home/runner/work/BilingualEmbeddings/BilingualEmbeddings/src/{module_file}"
            
            with open(module_path, 'r') as f:
                content = f.read()
                # Check for key elements
                if "class" in content and "def" in content:
                    print(f"✓ {module_name}: Contains classes and methods")
                else:
                    print(f"⚠ {module_name}: May be incomplete")
        except Exception as e:
            print(f"✗ {module_name}: Error - {e}")

def count_code_lines():
    """Count lines of code."""
    print("\n" + "=" * 70)
    print("Code Statistics")
    print("=" * 70)
    
    base_dir = "/home/runner/work/BilingualEmbeddings/BilingualEmbeddings"
    
    total_lines = 0
    file_count = 0
    
    print("\n📊 Python files:")
    for root, dirs, files in os.walk(f"{base_dir}/src"):
        for file in files:
            if file.endswith(".py"):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r') as f:
                        lines = len(f.readlines())
                        total_lines += lines
                        file_count += 1
                        rel_path = os.path.relpath(filepath, base_dir)
                        print(f"   {rel_path}: {lines} lines")
                except Exception as e:
                    print(f"   Error reading {file}: {e}")
    
    print(f"\n📈 Total: {file_count} Python files, {total_lines} lines of code")

if __name__ == "__main__":
    verify_structure()
    check_module_imports()
    count_code_lines()
    
    print("\n" + "=" * 70)
    print("Verification complete!")
    print("=" * 70)
