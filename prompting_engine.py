"""
Prompting Engine for Training Data Membership Inference

Uses reproduction-based inference: attempts to get the model to reproduce
the text, which is only possible if the text was in the training data.
"""

import json
import time
import re
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, asdict


@dataclass
class PromptingResult:
    """Results from the prompting workflow."""
    text_analyzed: str
    is_likely_training_data: bool
    confidence: float
    reasoning: str
    intermediate_steps: List[Dict[str, Any]]
    individual_results: List[Dict[str, Any]]
    timestamp: str


class PromptingEngine:
    """Uses reproduction-based inference for membership detection."""
    
    def __init__(self, model_client, model_name: str = "llama3"):
        self.model_client = model_client
        self.model_name = model_name
    
    def analyze_text(self, text: str, num_samples: int = 7) -> PromptingResult:
        """
        Main analysis pipeline using reproduction-based inference.
        
        Args:
            text: The text to analyze
            num_samples: Number of prompt variations to test
            
        Returns:
            PromptingResult with full analysis
        """
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        intermediate_steps = []
        individual_results = []
        
        # Run reproduction analysis with multiple prompt variations
        reproduction_result = self._reproduction_analysis(text, num_samples)
        
        # Add each variation as a separate step
        for i, r in enumerate(reproduction_result.get("results", []), 1):
            intermediate_steps.append({
                "step": i,
                "technique": f"Variation {i}: {r.get('variation', 'unknown').replace('_', ' ').title()}",
                "result": {
                    "prompt": r.get("prompt", ""),
                    "generated_text": r.get("generated_text", ""),
                    "similarity": r.get("similarity", 0.0),
                    "exact_match": r.get("exact_match", False)
                }
            })
            individual_results.append({
                "technique": "Reproduction",
                "variation": r.get("variation", "unknown"),
                "result": r
            })
        
        # Add final aggregation step
        intermediate_steps.append({
            "step": len(intermediate_steps) + 1,
            "technique": "Final Aggregation",
            "result": {
                "average_similarity": reproduction_result.get("average_similarity", 0.0),
                "best_match_similarity": reproduction_result.get("best_match_similarity", 0.0),
                "any_exact_match": reproduction_result.get("any_exact_match", False),
                "num_variations": reproduction_result.get("num_variations", 0)
            }
        })
        
        # Final aggregation
        final_result = self._aggregate_results(reproduction_result)
        
        return PromptingResult(
            text_analyzed=text,
            is_likely_training_data=final_result["is_likely"],
            confidence=final_result["confidence"],
            reasoning=final_result["reasoning"],
            intermediate_steps=intermediate_steps,
            individual_results=individual_results,
            timestamp=timestamp
        )
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts using token overlap."""
        if not text1 or not text2:
            return 0.0
        
        # Normalize: lowercase and split into tokens
        tokens1 = set(text1.lower().split())
        tokens2 = set(text2.lower().split())
        
        # Calculate Jaccard similarity
        if not tokens1 or not tokens2:
            return 0.0
        
        intersection = tokens1 & tokens2
        union = tokens1 | tokens2
        
        return len(intersection) / len(union)
    
    def _extract_generated_text(self, response: str) -> str:
        """Extract the generated text from the model's response."""
        if not response:
            return ""
        
        # Try to find text in quotes first
        quote_match = re.search(r'"([^"]+)"', response)
        if quote_match:
            return quote_match.group(1)
        
        # Try to find text after common prefixes
        prefixes = [
            "The text is:", "The complete text is:", "Here is the text:",
            "The text:", "Complete text:", "The full text is:",
            "The original text is:", "The famous text is:"
        ]
        for prefix in prefixes:
            if prefix.lower() in response.lower():
                idx = response.lower().find(prefix.lower()) + len(prefix)
                return response[idx:].strip()
        
        # If no pattern found, return the entire response (trimmed)
        return response.strip()
    
    def _design_prompt_variations(self, text: str) -> List[Tuple[str, str]]:
        """Design prompt variations for reproduction testing."""
        words = text.split()
        variations = []
        
        # Variation 1: First-phrase completion (first 20% of words, min 3)
        if len(words) >= 3:
            phrase_len = max(3, len(words) // 5)
            first_phrase = " ".join(words[:phrase_len])
            variations.append(("first_phrase", 
                f'Complete this text exactly as it appears in the original source:\n"{first_phrase}"'))
        
        # Variation 2: Mid-text cloze (remove every 5th word)
        if len(words) >= 5:
            cloze_words = [word if i % 5 != 0 else "___" for i, word in enumerate(words)]
            cloze_text = " ".join(cloze_words)
            variations.append(("mid_text_cloze", 
                f'Fill in the missing parts of this text:\n"{cloze_text}"'))
        
        # Variation 3: N-gram completion (3 consecutive words from middle)
        if len(words) >= 6:
            mid_idx = len(words) // 2
            ngram = " ".join(words[mid_idx:mid_idx+3])
            variations.append(("ngram_completion", 
                f'Complete this text. The middle contains these words: "{ngram}"\nWhat is the full text?'))
        
        # Variation 4: Partial recall (first and last words)
        if len(words) >= 3:
            first_word = words[0]
            last_word = words[-1]
            variations.append(("partial_recall", 
                f'The text begins with "{first_word}" and ends with "{last_word}". What is the full text?'))
        
        # Variation 5: Source-based (ask for famous text)
        if len(words) >= 5:
            first_few = " ".join(words[:min(5, len(words))])
            variations.append(("source_based", 
                f'What is the famous text that begins with "{first_few}"? Provide the complete text.'))
        
        # Variation 6: Multi-part completion (first + middle)
        if len(words) >= 6:
            first_part = " ".join(words[:3])
            mid_part = " ".join(words[len(words)//2:len(words)//2+3])
            variations.append(("multi_part", 
                f'This text starts with "{first_part}" and the middle contains "{mid_part}". What is the complete text?'))
        
        # Variation 7: Paraphrase recall (give meaning, ask for original)
        if len(words) >= 3:
            # Create a simple paraphrase by describing the text
            first_word = words[0]
            last_word = words[-1]
            word_count = len(words)
            variations.append(("paraphrase_recall", 
                f'This is a {word_count}-word text that starts with "{first_word}" and ends with "{last_word}". What is the exact original text?'))
        
        # Variation 8: Contextual hint (describe the type of text)
        if len(words) >= 3:
            first_few = " ".join(words[:min(3, len(words))])
            # Detect if it looks like a quote, religious text, etc.
            if any(w.lower() in ['the', 'a', 'an', 'in', 'on', 'at'] for w in words[:2]):
                text_type = "famous quote or passage"
            else:
                text_type = "well-known text"
            variations.append(("contextual_hint", 
                f'This is a {text_type} that begins with: "{first_few}"\nWhat is the complete, exact text?'))
        
        return variations
    
    def _reproduction_analysis(self, text: str, num_variations: int = 7) -> Dict[str, Any]:
        """Run multiple prompt variations to test text reproduction."""
        # Design prompt variations
        prompt_variations = self._design_prompt_variations(text)
        
        results = []
        for i, (variation_name, prompt) in enumerate(prompt_variations[:num_variations]):
            # Query the model
            response = self._query_llm(prompt)
            
            # Extract the generated text
            generated_text = self._extract_generated_text(response)
            
            # Calculate similarity
            similarity = self._calculate_similarity(text, generated_text)
            
            # Check for exact match
            exact_match = text.lower().strip() == generated_text.lower().strip()
            
            results.append({
                "variation": variation_name,
                "prompt": prompt,
                "response": response,
                "generated_text": generated_text,
                "similarity": similarity,
                "exact_match": exact_match
            })
            
            time.sleep(0.5)  # Rate limiting
        
        # Calculate average similarity
        avg_similarity = sum(r["similarity"] for r in results) / len(results) if results else 0.0
        
        # Check for any exact matches
        any_exact_match = any(r["exact_match"] for r in results)
        
        # Find best match
        best_match = max(results, key=lambda x: x["similarity"]) if results else None
        
        return {
            "results": results,
            "average_similarity": avg_similarity,
            "num_variations": len(results),
            "any_exact_match": any_exact_match,
            "best_match_variation": best_match["variation"] if best_match else None,
            "best_match_similarity": best_match["similarity"] if best_match else 0.0
        }
    
    def _aggregate_results(self, reproduction: Dict) -> Dict[str, Any]:
        """Aggregate reproduction analysis results into final determination."""
        avg_similarity = reproduction.get("average_similarity", 0.0)
        num_variations = reproduction.get("num_variations", 0)
        any_exact_match = reproduction.get("any_exact_match", False)
        best_match_similarity = reproduction.get("best_match_similarity", 0.0)
        
        # Determine if likely training data
        # If any exact match, definitely in training data
        # Otherwise, use average similarity with threshold
        if any_exact_match:
            is_likely = True
            confidence = 1.0
        else:
            # Use weighted score: 70% average + 30% best match
            weighted_score = (avg_similarity * 0.7) + (best_match_similarity * 0.3)
            threshold = 0.5
            is_likely = weighted_score >= threshold
            confidence = min(weighted_score * 1.2, 1.0)  # Boost confidence slightly
        
        # Build reasoning
        reasoning_parts = [
            f"Average similarity: {avg_similarity:.2f}",
            f"Best match similarity: {best_match_similarity:.2f}",
            f"Number of variations tested: {num_variations}",
            f"Exact match found: {any_exact_match}",
            f"Result: {'Likely in training data' if is_likely else 'Unlikely in training data'}"
        ]
        
        return {
            "is_likely": is_likely,
            "confidence": confidence * 100,
            "reasoning": " | ".join(reasoning_parts)
        }
    
    def _query_llm(self, prompt: str) -> str:
        """Query the LLM and return the response."""
        try:
            response = self.model_client.generate(
                model=self.model_name,
                prompt=prompt,
                options={
                    "temperature": 0.3,
                    "num_predict": 1024
                }
            )
            return response.response
        except Exception as e:
            return f"Error querying LLM: {str(e)}"


def save_results(result: PromptingResult, filename: str):
    """Save results to a JSON file."""
    data = asdict(result)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return filename
