"""
Main entry point for KDSH Character Backstory Verification.

Provides a simple CLI to run the entire pipeline.

Usage:
    # Run full pipeline (preprocess + index + predict)
    python main.py --all
    
    # Run with LLM reasoning (enhanced pipeline)
    python main.py --all --enhanced
    
    # Run individual steps
    python main.py --preprocess
    python main.py --build-indexes
    python main.py --predict
    
    # Quick predict (assumes indexes are built)
    python main.py --predict --test-only
"""

import sys
import argparse
from pathlib import Path
import subprocess


def run_command(command: str) -> int:
    """Run a shell command and return exit code."""
    print(f"\n{'='*60}")
    print(f"Running: {command}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(command, shell=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="KDSH Character Backstory Verification Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline (NLI only)
  python main.py --all
  
  # Run with LLM reasoning (Grok) - RECOMMENDED
  python main.py --all --enhanced
  
  # Run individual steps
  python main.py --preprocess
  python main.py --build-indexes
  python main.py --predict
  python main.py --predict --enhanced  # With LLM
  
  # Quick test prediction
  python main.py --predict --test-only
        """
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run complete pipeline (preprocess + index + predict)'
    )
    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='Run preprocessing step only'
    )
    parser.add_argument(
        '--build-indexes',
        action='store_true',
        help='Build retrieval indexes only'
    )
    parser.add_argument(
        '--predict',
        action='store_true',
        help='Run prediction pipeline only'
    )
    parser.add_argument(
        '--enhanced',
        action='store_true',
        help='Use enhanced pipeline with LLM reasoning (Grok)'
    )
    parser.add_argument(
        '--test-only',
        action='store_true',
        help='Only process test set (skip train evaluation)'
    )
    parser.add_argument(
        '--llm-threshold',
        type=float,
        default=0.7,
        help='NLI confidence threshold for LLM fallback (default: 0.7)'
    )
    
    args = parser.parse_args()
    
    # If no arguments, show help
    if not any([args.all, args.preprocess, args.build_indexes, args.predict]):
        parser.print_help()
        return 0
    
    exit_code = 0
    
    # Run preprocessing
    if args.all or args.preprocess:
        exit_code = run_command("python scripts/01_preprocess_books.py")
        if exit_code != 0:
            print(f"Error in preprocessing (exit code: {exit_code})")
            return exit_code
    
    # Build indexes
    if args.all or args.build_indexes:
        exit_code = run_command("python scripts/02_build_indexes.py")
        if exit_code != 0:
            print(f"Error building indexes (exit code: {exit_code})")
            return exit_code
    
    # Run prediction
    if args.all or args.predict:
        test_flag = "--test-only" if args.test_only else ""
        
        if args.enhanced:
            # Use enhanced pipeline with LLM
            threshold_flag = f"--llm-threshold {args.llm_threshold}"
            exit_code = run_command(f"python scripts/04_run_enhanced_pipeline.py {test_flag} {threshold_flag}")
        else:
            # Use standard NLI-only pipeline
            exit_code = run_command(f"python scripts/03_run_pipeline.py {test_flag}")
        
        if exit_code != 0:
            print(f"Error in prediction (exit code: {exit_code})")
            return exit_code
    
    print("\n" + "="*60)
    print("✓ Pipeline completed successfully!")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
