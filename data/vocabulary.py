# data/vocabulary.py
import json
from collections import Counter
from typing import List, Dict, Optional
import pickle


class Vocabulary:
    """Vocabulary class for managing word-to-index mappings."""
    
    PAD_TOKEN = '<PAD>'
    START_TOKEN = '<START>'
    END_TOKEN = '<END>'
    UNK_TOKEN = '<UNK>'
    
    SPECIAL_TOKENS = [PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN]
    
    def __init__(self, min_freq: int = 5, max_size: Optional[int] = None):
        """
        Initialize vocabulary.
        
        Args:
            min_freq: Minimum frequency for a word to be included
            max_size: Maximum vocabulary size (None for unlimited)
        """
        self.min_freq = min_freq
        self.max_size = max_size
        
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.word_freq: Counter = Counter()
        
        # Add special tokens
        for token in self.SPECIAL_TOKENS:
            self._add_word(token)
    
    def _add_word(self, word: str) -> int:
        """Add a word to vocabulary."""
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
            return idx
        return self.word2idx[word]
    
    def build_vocabulary(self, captions: List[List[str]]):
        """
        Build vocabulary from captions.
        
        Args:
            captions: List of tokenized captions (list of word lists)
        """
        # Count word frequencies
        for caption in captions:
            self.word_freq.update(caption)
        
        # Get words meeting frequency threshold
        valid_words = [
            word for word, freq in self.word_freq.items()
            if freq >= self.min_freq
        ]
        
        # Sort by frequency (most common first)
        valid_words.sort(key=lambda x: self.word_freq[x], reverse=True)
        
        # Limit vocabulary size if specified
        if self.max_size is not None:
            # Account for special tokens already added
            max_words = self.max_size - len(self.SPECIAL_TOKENS)
            valid_words = valid_words[:max_words]
        
        # Add words to vocabulary
        for word in valid_words:
            self._add_word(word)
        
        print(f"Built vocabulary with {len(self.word2idx)} words")
        print(f"Total unique words in corpus: {len(self.word_freq)}")
        print(f"Words meeting min_freq threshold: {len(valid_words)}")
    
    def encode(self, caption: List[str], add_special_tokens: bool = True) -> List[int]:
        """
        Encode caption to indices.
        
        Args:
            caption: List of words
            add_special_tokens: Whether to add START and END tokens
            
        Returns:
            List of word indices
        """
        indices = []
        
        if add_special_tokens:
            indices.append(self.word2idx[self.START_TOKEN])
        
        for word in caption:
            idx = self.word2idx.get(word, self.word2idx[self.UNK_TOKEN])
            indices.append(idx)
        
        if add_special_tokens:
            indices.append(self.word2idx[self.END_TOKEN])
        
        return indices
    
    def decode(self, indices: List[int], skip_special_tokens: bool = True) -> List[str]:
        """
        Decode indices to caption.
        
        Args:
            indices: List of word indices
            skip_special_tokens: Whether to skip special tokens in output
            
        Returns:
            List of words
        """
        words = []
        for idx in indices:
            word = self.idx2word.get(idx, self.UNK_TOKEN)
            
            if skip_special_tokens and word in self.SPECIAL_TOKENS:
                if word == self.END_TOKEN:
                    break
                continue
            
            words.append(word)
        
        return words
    
    def decode_to_sentence(self, indices: List[int], skip_special_tokens: bool = True) -> str:
        """Decode indices to sentence string."""
        words = self.decode(indices, skip_special_tokens)
        return ' '.join(words)
    
    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self.word2idx)
    
    @property
    def pad_idx(self) -> int:
        """Return padding token index."""
        return self.word2idx[self.PAD_TOKEN]
    
    @property
    def start_idx(self) -> int:
        """Return start token index."""
        return self.word2idx[self.START_TOKEN]
    
    @property
    def end_idx(self) -> int:
        """Return end token index."""
        return self.word2idx[self.END_TOKEN]
    
    @property
    def unk_idx(self) -> int:
        """Return unknown token index."""
        return self.word2idx[self.UNK_TOKEN]
    
    def save(self, path: str):
        """Save vocabulary to file."""
        vocab_dict = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'word_freq': dict(self.word_freq),
            'min_freq': self.min_freq,
            'max_size': self.max_size,
        }
        with open(path, 'wb') as f:
            pickle.dump(vocab_dict, f)
        print(f"Vocabulary saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'Vocabulary':
        """Load vocabulary from file."""
        with open(path, 'rb') as f:
            vocab_dict = pickle.load(f)
        
        vocab = cls(
            min_freq=vocab_dict['min_freq'],
            max_size=vocab_dict['max_size']
        )
        vocab.word2idx = vocab_dict['word2idx']
        vocab.idx2word = {int(k): v for k, v in vocab_dict['idx2word'].items()}
        vocab.word_freq = Counter(vocab_dict['word_freq'])
        
        print(f"Vocabulary loaded from {path} ({len(vocab)} words)")
        return vocab