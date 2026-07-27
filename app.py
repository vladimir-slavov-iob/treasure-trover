"""
Treasure Trover

A desktop application that checks whether text is present in a local LLM's training data
using state-of-the-art prompting techniques.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
import json
import time
import os
import sys
from datetime import datetime
from pathlib import Path

import ollama

from prompting_engine import PromptingEngine, PromptingResult, save_results


class TrainingDataChecker:
    """Main application class for the Treasure Trover."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Treasure Trover")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        # Configure style
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Variables
        self.model_name = tk.StringVar(value="llama3")
        self.is_analyzing = False
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)
        
        # Create GUI
        self._create_widgets()
        
        # Check Ollama connection
        self._check_ollama_connection()
    
    def _create_widgets(self):
        """Create all GUI widgets."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="Treasure Trover",
            font=('Helvetica', 16, 'bold')
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))
        
        # Model selection
        model_frame = ttk.LabelFrame(main_frame, text="Model Configuration", padding="5")
        model_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(model_frame, text="Model Name:").grid(row=0, column=0, padx=(0, 5))
        model_entry = ttk.Entry(model_frame, textvariable=self.model_name, width=30)
        model_entry.grid(row=0, column=1, padx=(0, 10))
        
        self.status_label = ttk.Label(model_frame, text="Checking connection...", foreground="orange")
        self.status_label.grid(row=0, column=2)
        
        # Input section
        input_frame = ttk.LabelFrame(main_frame, text="Text Input", padding="5")
        input_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        input_frame.columnconfigure(0, weight=1)
        input_frame.rowconfigure(0, weight=1)
        
        self.input_text = scrolledtext.ScrolledText(
            input_frame,
            height=8,
            wrap=tk.WORD,
            font=('Consolas', 10)
        )
        self.input_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=(0, 10))
        
        self.analyze_button = ttk.Button(
            button_frame,
            text="Analyze Text",
            command=self._start_analysis,
            style='Accent.TButton'
        )
        self.analyze_button.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(
            button_frame,
            text="Clear",
            command=self._clear_text
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(
            button_frame,
            text="Open Results Folder",
            command=self._open_results_folder
        ).pack(side=tk.LEFT)
        
        # Progress bar
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Output section
        output_frame = ttk.LabelFrame(main_frame, text="Analysis Results", padding="5")
        output_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(0, weight=1)
        
        # Create notebook for results
        self.notebook = ttk.Notebook(output_frame)
        self.notebook.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Summary tab
        summary_frame = ttk.Frame(self.notebook)
        self.notebook.add(summary_frame, text="Summary")
        summary_frame.columnconfigure(0, weight=1)
        summary_frame.rowconfigure(0, weight=1)
        
        self.summary_text = scrolledtext.ScrolledText(
            summary_frame,
            height=12,
            wrap=tk.WORD,
            font=('Consolas', 10),
            state=tk.DISABLED
        )
        self.summary_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Detailed steps tab
        steps_frame = ttk.Frame(self.notebook)
        self.notebook.add(steps_frame, text="Intermediate Steps")
        steps_frame.columnconfigure(0, weight=1)
        steps_frame.rowconfigure(0, weight=1)
        
        self.steps_text = scrolledtext.ScrolledText(
            steps_frame,
            height=12,
            wrap=tk.WORD,
            font=('Consolas', 10),
            state=tk.DISABLED
        )
        self.steps_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # JSON output tab
        json_frame = ttk.Frame(self.notebook)
        self.notebook.add(json_frame, text="JSON Output")
        json_frame.columnconfigure(0, weight=1)
        json_frame.rowconfigure(0, weight=1)
        
        self.json_text = scrolledtext.ScrolledText(
            json_frame,
            height=12,
            wrap=tk.WORD,
            font=('Consolas', 10),
            state=tk.DISABLED
        )
        self.json_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure output frame weight
        main_frame.rowconfigure(5, weight=1)
        
        # Status bar
        self.status_bar = ttk.Label(
            main_frame,
            text="Ready",
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        self.status_bar.grid(row=6, column=0, columnspan=2, sticky=(tk.W, tk.E))
    
    def _check_ollama_connection(self):
        """Check if Ollama is running and the model is available."""
        def check():
            try:
                # Test connection
                response = ollama.list()
                models = [m['name'] for m in response.get('models', [])]
                
                current_model = self.model_name.get()
                if any(current_model in m for m in models):
                    self.root.after(0, lambda: self._update_status(f"Connected - Model '{current_model}' available", "green"))
                elif models:
                    self.root.after(0, lambda: self._update_status(
                        f"Connected - Available models: {', '.join(models[:3])}...", 
                        "orange"
                    ))
                else:
                    self.root.after(0, lambda: self._update_status("Connected - No models installed", "orange"))
            except Exception as e:
                self.root.after(0, lambda: self._update_status(
                    f"Ollama not running - Please start Ollama first", 
                    "red"
                ))
        
        threading.Thread(target=check, daemon=True).start()
    
    def _update_status(self, text: str, color: str = "black"):
        """Update the status label."""
        self.status_label.config(text=text, foreground=color)
    
    def _start_analysis(self):
        """Start the text analysis in a background thread."""
        text = self.input_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Warning", "Please enter some text to analyze.")
            return
        
        if self.is_analyzing:
            messagebox.showwarning("Warning", "Analysis already in progress.")
            return
        
        self.is_analyzing = True
        self.analyze_button.config(state=tk.DISABLED)
        self.progress.start()
        self.status_bar.config(text="Starting analysis...")
        
        # Run analysis in background thread
        thread = threading.Thread(
            target=self._run_analysis,
            args=(text,),
            daemon=True
        )
        thread.start()
    
    def _run_analysis(self, text: str):
        """Run the analysis pipeline."""
        try:
            # Initialize model client
            client = ollama
            model_name = self.model_name.get()
            
            # Create prompting engine
            engine = PromptingEngine(client, model_name)
            
            self.root.after(0, lambda: self.status_bar.config(text="Running perplexity analysis..."))
            time.sleep(0.1)
            
            # Run analysis
            result = engine.analyze_text(text, num_samples=3)
            
            # Save results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"analysis_{timestamp}.json"
            filepath = self.results_dir / filename
            save_results(result, str(filepath))
            
            # Update UI with results
            self.root.after(0, lambda: self._display_results(result, str(filepath)))
            
        except Exception as e:
            self.root.after(0, lambda: self._show_error(str(e)))
        finally:
            self.root.after(0, self._analysis_complete)
    
    def _display_results(self, result: PromptingResult, filepath: str):
        """Display the analysis results in the GUI."""
        # Summary
        self.summary_text.config(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        
        summary = f"""ANALYSIS SUMMARY
{'='*50}

Text Analyzed: {result.text_analyzed[:100]}{'...' if len(result.text_analyzed) > 100 else ''}

RESULT: {'LIKELY IN TRAINING DATA' if result.is_likely_training_data else 'UNLIKELY IN TRAINING DATA'}
Confidence: {result.confidence:.1f}%

REASONING:
{result.reasoning}

Results saved to: {filepath}
"""
        self.summary_text.insert("1.0", summary)
        self.summary_text.config(state=tk.DISABLED)
        
        # Intermediate steps
        self.steps_text.config(state=tk.NORMAL)
        self.steps_text.delete("1.0", tk.END)
        
        steps_content = "INTERMEDIATE STEPS\n" + "="*50 + "\n\n"
        for step in result.intermediate_steps:
            steps_content += f"Variation {step.get('step', '?')}: {step.get('technique', 'Unknown')}\n"
            steps_content += "-"*40 + "\n"
            
            if 'result' in step:
                result_data = step['result']
                if isinstance(result_data, dict):
                    for key, value in result_data.items():
                        if key != 'raw_response':
                            steps_content += f"  {key}: {value}\n"
                else:
                    steps_content += f"  {result_data}\n"
            steps_content += "\n"
        
        self.steps_text.insert("1.0", steps_content)
        self.steps_text.config(state=tk.DISABLED)
        
        # JSON output
        self.json_text.config(state=tk.NORMAL)
        self.json_text.delete("1.0", tk.END)
        
        import dataclasses
        json_data = dataclasses.asdict(result)
        json_str = json.dumps(json_data, indent=2, ensure_ascii=False)
        self.json_text.insert("1.0", json_str)
        self.json_text.config(state=tk.DISABLED)
        
        self.status_bar.config(text=f"Analysis complete. Results saved to {filepath}")
    
    def _show_error(self, error_msg: str):
        """Show error message."""
        messagebox.showerror("Error", f"Analysis failed:\n{error_msg}")
        self.status_bar.config(text=f"Error: {error_msg}")
    
    def _analysis_complete(self):
        """Cleanup after analysis."""
        self.is_analyzing = False
        self.analyze_button.config(state=tk.NORMAL)
        self.progress.stop()
    
    def _clear_text(self):
        """Clear the input text."""
        self.input_text.delete("1.0", tk.END)
    
    def _open_results_folder(self):
        """Open the results folder in the file manager."""
        import subprocess
        import platform
        
        try:
            if platform.system() == 'Darwin':  # macOS
                subprocess.run(['open', str(self.results_dir)])
            elif platform.system() == 'Windows':
                subprocess.run(['explorer', str(self.results_dir)])
            else:  # Linux
                subprocess.run(['xdg-open', str(self.results_dir)])
        except Exception as e:
            messagebox.showinfo("Info", f"Results folder: {self.results_dir.absolute()}")


def main():
    """Main entry point."""
    root = tk.Tk()
    app = TrainingDataChecker(root)
    root.mainloop()


if __name__ == "__main__":
    main()
