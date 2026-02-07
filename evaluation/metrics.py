# evaluation/metrics.py
import torch
import numpy as np
from typing import List, Dict
from collections import defaultdict


class BLEUScore:
    """BLEU score calculator."""
    
    def __init__(self, n: int = 4):
        """
        Initialize BLEU calculator.
        
        Args:
            n: Maximum n-gram order
        """
        self.n = n
    
    def compute_bleu(
        self,
        references: List[List[str]],
        hypothesis: List[str],
    ) -> Dict[str, float]:
        """
        Compute BLEU scores.
        
        Args:
            references: List of reference captions (each is list of words)
            hypothesis: Hypothesis caption (list of words)
            
        Returns:
            Dictionary of BLEU-1 to BLEU-n scores
        """
        # Compute n-gram precision for each n
        precisions = []
        
        for n in range(1, self.n + 1):
            # Get n-grams from hypothesis
            hyp_ngrams = self._get_ngrams(hypothesis, n)
            
            # Get n-grams from references
            ref_ngrams_list = [self._get_ngrams(ref, n) for ref in references]
            
            # Count matches
            matches = 0
            total = sum(hyp_ngrams.values())
            
            if total == 0:
                precisions.append(0.0)
                continue
            
            for ngram, count in hyp_ngrams.items():
                # Max count in any reference
                max_ref_count = max(
                    ref_ngrams.get(ngram, 0) for ref_ngrams in ref_ngrams_list
                )
                matches += min(count, max_ref_count)
            
            precisions.append(matches / total if total > 0 else 0.0)
        
        # Brevity penalty
        hyp_len = len(hypothesis)
        ref_lens = [len(ref) for ref in references]
        closest_ref_len = min(ref_lens, key=lambda x: abs(x - hyp_len))
        
        if hyp_len < closest_ref_len:
            bp = np.exp(1 - closest_ref_len / hyp_len) if hyp_len > 0 else 0
        else:
            bp = 1.0
        
        # Compute BLEU scores
        bleu_scores = {}
        for n in range(1, self.n + 1):
            if precisions[n - 1] == 0:
                bleu_scores[f'BLEU-{n}'] = 0.0
            else:
                # Geometric mean of precisions
                log_precisions = [np.log(p) if p > 0 else float('-inf') for p in precisions[:n]]
                if any(p == float('-inf') for p in log_precisions):
                    bleu_scores[f'BLEU-{n}'] = 0.0
                else:
                    bleu_scores[f'BLEU-{n}'] = bp * np.exp(np.mean(log_precisions))
        
        return bleu_scores
    
    def _get_ngrams(self, words: List[str], n: int) -> Dict[tuple, int]:
        """Get n-gram counts."""
        ngrams = defaultdict(int)
        for i in range(len(words) - n + 1):
            ngram = tuple(words[i:i + n])
            ngrams[ngram] += 1
        return ngrams


def compute_metrics(
    predictions: List[List[str]],
    references: List[List[List[str]]],
) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        predictions: List of predicted captions (each is list of words)
        references: List of reference caption lists (each image has multiple references)
        
    Returns:
        Dictionary of metrics
    """
    bleu_calculator = BLEUScore(n=4)
    
    all_bleu_scores = defaultdict(list)
    
    for pred, refs in zip(predictions, references):
        # Compute BLEU for this sample
        bleu_scores = bleu_calculator.compute_bleu(refs, pred)
        
        for key, value in bleu_scores.items():
            all_bleu_scores[key].append(value)
    
    # Average across all samples
    avg_metrics = {}
    for key, values in all_bleu_scores.items():
        avg_metrics[key] = np.mean(values)
    
    return avg_metrics