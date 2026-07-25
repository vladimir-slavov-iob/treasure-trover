"""
CLI version of the Treasure Trover.

Use this when tkinter is not available or for headless operation.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import ollama

from prompting_engine import PromptingEngine, save_results


def main():
    parser = argparse.ArgumentParser(
        description="Treasure Trover",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 app_cli.py "The quick brown fox jumps over the lazy dog"
  python3 app_cli.py -f input.txt
  python3 app_cli.py -m llama3 -n 5 "Your text here"
        """
    )
    
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to analyze"
    )
    
    parser.add_argument(
        "-f", "--file",
        help="Read text from file instead of command line"
    )
    
    parser.add_argument(
        "-m", "--model",
        default="llama3",
        help="Model name to use (default: llama3)"
    )
    
    parser.add_argument(
        "-n", "--num-samples",
        type=int,
        default=8,
        help="Number of prompt variations (default: 8)"
    )
    
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: results/analysis_<timestamp>.json)"
    )
    
    args = parser.parse_args()
    
    # Get text to analyze
    if args.file:
        try:
            with open(args.file, 'r', encoding='utf-8') as f:
                text = f.read()
        except FileNotFoundError:
            print(f"Error: File not found: {args.file}")
            sys.exit(1)
    elif args.text:
        text = args.text
    else:
        print("Reading text from stdin (Ctrl+D to finish):")
        try:
            text = sys.stdin.read()
        except EOFError:
            pass
    
    if not text.strip():
        print("Error: No text provided for analysis.")
        sys.exit(1)
    
    # Check Ollama connection
    print(f"Checking connection to Ollama...")
    try:
        response = ollama.list()
        models = [m.model for m in response.models]
        
        if not models:
            print("Error: No models available. Please pull a model first:")
            print(f"  ollama pull {args.model}")
            sys.exit(1)
        
        model_available = any(args.model in m for m in models)
        if not model_available:
            print(f"Warning: Model '{args.model}' not found.")
            print(f"Available models: {', '.join(models)}")
            print(f"Pulling '{args.model}'...")
            ollama.pull(args.model)
            
    except Exception as e:
        print(f"Error: Cannot connect to Ollama. Is it running?")
        print(f"Start Ollama with: ollama serve")
        print(f"Error details: {e}")
        sys.exit(1)
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Initialize engine
    engine = PromptingEngine(ollama, args.model)
    
    # Run analysis
    print(f"\nAnalyzing text ({len(text)} characters)...")
    print(f"Model: {args.model}")
    print(f"Prompt variations: {args.num_samples}")
    print("-" * 50)
    
    start_time = time.time()
    
    result = engine.analyze_text(text, num_samples=args.num_samples)
    
    elapsed = time.time() - start_time
    
    # Save results
    if args.output:
        filepath = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = str(results_dir / f"analysis_{timestamp}.json")
    
    save_results(result, filepath)
    
    # Print summary
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETE")
    print("=" * 50)
    print(f"\nResult: {'LIKELY IN TRAINING DATA' if result.is_likely_training_data else 'UNLIKELY IN TRAINING DATA'}")
    print(f"Confidence: {result.confidence:.1f}%")
    print(f"Time elapsed: {elapsed:.1f} seconds")
    print(f"\nReasoning:")
    print(f"  {result.reasoning}")
    print(f"\nResults saved to: {filepath}")
    
    # Print intermediate steps
    print("\n" + "-" * 50)
    print("INTERMEDIATE STEPS")
    print("-" * 50)
    
    for step in result.intermediate_steps:
        print(f"\nStep {step.get('step', '?')}: {step.get('technique', 'Unknown')}")
        print("-" * 40)
        
        if 'result' in step:
            result_data = step['result']
            if isinstance(result_data, dict):
                for key, value in result_data.items():
                    if key != 'raw_response':
                        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
