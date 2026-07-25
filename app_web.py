"""
Web-based GUI version of the Treasure Trover.

This version runs as a web server and can be accessed from any browser.
No tkinter required.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify
import threading

import ollama
from prompting_engine import PromptingEngine, save_results

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Treasure Trover</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #eee;
            min-height: 100vh;
            padding: 20px;
        }
        .container { max-width: 1000px; margin: 0 auto; }
        h1 { 
            text-align: center;
            margin-bottom: 20px;
            color: #00d4ff;
            font-size: 1.8em;
        }
        .card {
            background: #16213e;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            border: 1px solid #0f3460;
        }
        .card h2 {
            color: #00d4ff;
            margin-bottom: 15px;
            font-size: 1.2em;
        }
        label {
            display: block;
            margin-bottom: 5px;
            color: #aaa;
            font-size: 0.9em;
        }
        input[type="text"], textarea {
            width: 100%;
            padding: 10px;
            border: 1px solid #0f3460;
            border-radius: 6px;
            background: #0a0a1a;
            color: #eee;
            font-size: 1em;
            margin-bottom: 15px;
        }
        input[type="text"]:focus, textarea:focus {
            outline: none;
            border-color: #00d4ff;
        }
        textarea { min-height: 150px; resize: vertical; font-family: monospace; }
        .row { display: flex; gap: 15px; }
        .row > div { flex: 1; }
        button {
            background: #00d4ff;
            color: #000;
            border: none;
            padding: 12px 30px;
            border-radius: 6px;
            font-size: 1em;
            font-weight: bold;
            cursor: pointer;
            transition: background 0.2s;
        }
        button:hover { background: #00b8d4; }
        button:disabled { background: #555; cursor: not-allowed; }
        #status {
            text-align: center;
            margin: 15px 0;
            color: #aaa;
            min-height: 24px;
        }
        #status.error { color: #ff6b6b; }
        #status.success { color: #51cf66; }
        .result-box {
            background: #0a0a1a;
            border-radius: 8px;
            padding: 15px;
            margin-top: 15px;
            white-space: pre-wrap;
            font-family: monospace;
            font-size: 0.9em;
            max-height: 500px;
            overflow-y: auto;
            line-height: 1.5;
        }
        .verdict {
            font-size: 1.4em;
            font-weight: bold;
            text-align: center;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 15px;
        }
        .verdict.likely { background: #2d5016; color: #51cf66; }
        .verdict.unlikely { background: #5c1a1a; color: #ff6b6b; }
        .tabs { display: flex; gap: 5px; margin-bottom: 10px; }
        .tab {
            padding: 8px 16px;
            background: #0f3460;
            border: none;
            border-radius: 6px;
            color: #aaa;
            cursor: pointer;
            font-size: 0.9em;
        }
        .tab.active { background: #00d4ff; color: #000; font-weight: bold; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .spinner { 
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid #333;
            border-top-color: #00d4ff;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            vertical-align: middle;
            margin-right: 8px;
        }
        @keyframes spin { to { transform: rotate(360deg); } }
        .model-status {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 0.8em;
            font-weight: bold;
        }
        .model-status.connected { background: #2d5016; color: #51cf66; }
        .model-status.disconnected { background: #5c1a1a; color: #ff6b6b; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Treasure Trover</h1>
        
        <div class="card">
            <h2>Configuration</h2>
            <div class="row">
                <div>
                    <label>Model Name</label>
                    <input type="text" id="model" value="qwen2:0.5b">
                </div>
                <div>
                    <label>Prompt Variations</label>
                    <input type="text" id="num-samples" value="8">
                </div>
                <div style="display:flex; align-items:flex-end;">
                    <span id="model-status" class="model-status disconnected">Checking...</span>
                </div>
            </div>
        </div>
        
        <div class="card">
            <h2>Text to Analyze</h2>
            <textarea id="input-text" placeholder="Enter text to check if it's in the model's training data...">In the beginning God created the heaven and the earth.</textarea>
            <button id="analyze-btn" onclick="analyze()">Analyze Text</button>
            <div id="status"></div>
        </div>
        
        <div class="card" id="results-card" style="display:none;">
            <h2>Results</h2>
            <div id="verdict" class="verdict"></div>
            
            <div class="tabs">
                <button class="tab active" onclick="showTab('summary')">Summary</button>
                <button class="tab" onclick="showTab('steps')">Intermediate Steps</button>
                <button class="tab" onclick="showTab('json')">JSON Output</button>
            </div>
            
            <div id="tab-summary" class="tab-content active">
                <div class="result-box" id="summary-content"></div>
            </div>
            <div id="tab-steps" class="tab-content">
                <div class="result-box" id="steps-content"></div>
            </div>
            <div id="tab-json" class="tab-content">
                <div class="result-box" id="json-content"></div>
            </div>
        </div>
    </div>
    
    <script>
        // Check model status on load
        fetch('/api/status')
            .then(r => r.json())
            .then(data => {
                const el = document.getElementById('model-status');
                if (data.connected) {
                    el.textContent = 'Connected - ' + data.models.join(', ');
                    el.className = 'model-status connected';
                } else {
                    el.textContent = 'Disconnected';
                    el.className = 'model-status disconnected';
                }
            });
        
        function showTab(name) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
            event.target.classList.add('active');
            document.getElementById('tab-' + name).classList.add('active');
        }
        
        function analyze() {
            const text = document.getElementById('input-text').value.trim();
            if (!text) {
                alert('Please enter some text to analyze.');
                return;
            }
            
            const btn = document.getElementById('analyze-btn');
            const status = document.getElementById('status');
            
            btn.disabled = true;
            btn.innerHTML = '<span class="spinner"></span>Analyzing...';
            status.innerHTML = '<span class="spinner"></span>Running analysis pipeline...';
            status.className = '';
            
            fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    text: text,
                    model: document.getElementById('model').value,
                    num_samples: parseInt(document.getElementById('num-samples').value) || 3
                })
            })
            .then(r => r.json())
            .then(data => {
                btn.disabled = false;
                btn.textContent = 'Analyze Text';
                
                if (data.error) {
                    status.innerHTML = 'Error: ' + data.error;
                    status.className = 'error';
                    return;
                }
                
                status.innerHTML = 'Analysis complete! Results saved to ' + data.filepath;
                status.className = 'success';
                
                document.getElementById('results-card').style.display = 'block';
                
                const verdict = document.getElementById('verdict');
                if (data.result.is_likely_training_data) {
                    verdict.textContent = 'LIKELY IN TRAINING DATA (' + data.result.confidence.toFixed(1) + '% confidence)';
                    verdict.className = 'verdict likely';
                } else {
                    verdict.textContent = 'UNLIKELY IN TRAINING DATA (' + data.result.confidence.toFixed(1) + '% confidence)';
                    verdict.className = 'verdict unlikely';
                }
                
                document.getElementById('summary-content').textContent = 
                    'Text: ' + data.result.text_analyzed + '\\n\\n' +
                    'Reasoning: ' + data.result.reasoning;
                
                let stepsText = 'INTERMEDIATE STEPS\\n' + '='.repeat(50) + '\\n\\n';
                data.result.intermediate_steps.forEach(step => {
                    stepsText += 'Step ' + (step.step || '?') + ': ' + (step.technique || 'Unknown') + '\\n';
                    stepsText += '-'.repeat(40) + '\\n';
                    if (step.result) {
                        Object.entries(step.result).forEach(([k, v]) => {
                            if (k !== 'raw_response') {
                                stepsText += '  ' + k + ': ' + JSON.stringify(v) + '\\n';
                            }
                        });
                    }
                    stepsText += '\\n';
                });
                document.getElementById('steps-content').textContent = stepsText;
                
                document.getElementById('json-content').textContent = JSON.stringify(data.result, null, 2);
            })
            .catch(err => {
                btn.disabled = false;
                btn.textContent = 'Analyze Text';
                status.innerHTML = 'Error: ' + err.message;
                status.className = 'error';
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/status')
def status():
    try:
        response = ollama.list()
        models = [m.model for m in response.models]
        return jsonify({"connected": True, "models": models})
    except Exception as e:
        return jsonify({"connected": False, "error": str(e)})

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    text = data.get('text', '')
    model_name = data.get('model', 'qwen2:0.5b')
    num_samples = data.get('num_samples', 8)
    
    if not text.strip():
        return jsonify({"error": "No text provided"})
    
    try:
        engine = PromptingEngine(ollama, model_name)
        result = engine.analyze_text(text, num_samples=num_samples)
        
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = str(results_dir / f"analysis_{timestamp}.json")
        save_results(result, filepath)
        
        from dataclasses import asdict
        return jsonify({
            "result": asdict(result),
            "filepath": filepath
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    print("Starting web server at http://localhost:5000")
    print("Open this URL in your browser to use the GUI.")
    app.run(host='0.0.0.0', port=5000, debug=False)
