"""
Verify installation and setup.

This script checks that all dependencies are installed correctly
and the environment is ready to run the pipeline.

Usage:
    python scripts/verify_setup.py
"""

import sys
from pathlib import Path

def check_imports():
    """Check if all required packages are installed."""
    print("Checking Python packages...")
    
    required_packages = [
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('sklearn', 'scikit-learn'),
        ('spacy', 'spacy'),
        ('nltk', 'nltk'),
        ('rank_bm25', 'rank-bm25'),
        ('faiss', 'faiss-cpu'),
        ('sentence_transformers', 'sentence-transformers'),
        ('transformers', 'transformers'),
        ('torch', 'torch'),
        ('yaml', 'pyyaml'),
        ('loguru', 'loguru'),
        ('tqdm', 'tqdm'),
    ]
    
    missing = []
    for package, pip_name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {pip_name}")
        except ImportError:
            print(f"  ✗ {pip_name} - NOT FOUND")
            missing.append(pip_name)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install with: pip install " + " ".join(missing))
        return False
    
    print("\n✓ All packages installed")
    return True


def check_spacy_model():
    """Check if spaCy model is downloaded."""
    print("\nChecking spaCy model...")
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        print("  ✓ en_core_web_sm model found")
        return True
    except OSError:
        print("  ✗ en_core_web_sm model NOT FOUND")
        print("Install with: python -m spacy download en_core_web_sm")
        return False


def check_data_files():
    """Check if required data files exist."""
    print("\nChecking data files...")
    
    required_files = [
        "Data/books/The Count of Monte Cristo.txt",
        "Data/books/In search of the castaways.txt",
        "Data/raw/train.csv",
        "Data/raw/test.csv",
        "config/config.yaml",
    ]
    
    all_exist = True
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} - NOT FOUND")
            all_exist = False
    
    if not all_exist:
        print("\n❌ Some data files are missing")
        return False
    
    print("\n✓ All data files found")
    return True


def check_directory_structure():
    """Check if required directories exist."""
    print("\nChecking directory structure...")
    
    required_dirs = [
        "src/preprocessing",
        "src/retrieval",
        "src/reranking",
        "src/verification",
        "src/pipeline",
        "src/utils",
        "scripts",
        "config",
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        if Path(dir_path).exists():
            print(f"  ✓ {dir_path}/")
        else:
            print(f"  ✗ {dir_path}/ - NOT FOUND")
            all_exist = False
    
    if not all_exist:
        print("\n❌ Some directories are missing")
        return False
    
    print("\n✓ All directories found")
    return True


def check_python_version():
    """Check Python version."""
    print("Checking Python version...")
    
    version = sys.version_info
    print(f"  Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("  ✗ Python 3.8+ required")
        return False
    
    print("  ✓ Python version OK")
    return True


def main():
    print("="*60)
    print("KDSH Setup Verification")
    print("="*60)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Python Packages", check_imports),
        ("spaCy Model", check_spacy_model),
        ("Data Files", check_data_files),
        ("Directory Structure", check_directory_structure),
    ]
    
    results = []
    for name, check_func in checks:
        result = check_func()
        results.append((name, result))
        print()
    
    print("="*60)
    print("SUMMARY")
    print("="*60)
    
    all_passed = True
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:10} {name}")
        if not result:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n✅ All checks passed! You're ready to run the pipeline.")
        print("\nNext steps:")
        print("  1. python main.py --all")
        print("  2. Check Data/outputs/submission.csv")
        return 0
    else:
        print("\n❌ Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
