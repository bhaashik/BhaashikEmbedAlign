"""
Corpus processing utilities for parallel, comparable, and monolingual corpora.
"""

import os
from typing import List, Tuple, Iterator, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ParallelCorpusReader:
    """
    Reader for parallel corpora in various formats.
    """
    
    def __init__(
        self,
        source_file: str,
        target_file: str,
        encoding: str = "utf-8"
    ):
        """
        Initialize ParallelCorpusReader.
        
        Args:
            source_file: Path to source language file
            target_file: Path to target language file
            encoding: File encoding
        """
        self.source_file = source_file
        self.target_file = target_file
        self.encoding = encoding
        
        logger.info(f"Initialized ParallelCorpusReader: {source_file} <-> {target_file}")
    
    def read_sentences(self, max_lines: Optional[int] = None) -> List[Tuple[str, str]]:
        """
        Read parallel sentences from files.
        
        Args:
            max_lines: Maximum number of lines to read (None for all)
            
        Returns:
            List of (source_sentence, target_sentence) tuples
        """
        logger.info("Reading parallel corpus")
        
        sentences = []
        
        with open(self.source_file, "r", encoding=self.encoding) as src_f, \
             open(self.target_file, "r", encoding=self.encoding) as tgt_f:
            
            for i, (src_line, tgt_line) in enumerate(zip(src_f, tgt_f)):
                if max_lines and i >= max_lines:
                    break
                
                src_sent = src_line.strip()
                tgt_sent = tgt_line.strip()
                
                if src_sent and tgt_sent:
                    sentences.append((src_sent, tgt_sent))
        
        logger.info(f"Read {len(sentences)} parallel sentences")
        return sentences
    
    def iter_sentences(self) -> Iterator[Tuple[str, str]]:
        """
        Iterate over parallel sentences (memory efficient).
        
        Yields:
            (source_sentence, target_sentence) tuples
        """
        with open(self.source_file, "r", encoding=self.encoding) as src_f, \
             open(self.target_file, "r", encoding=self.encoding) as tgt_f:
            
            for src_line, tgt_line in zip(src_f, tgt_f):
                src_sent = src_line.strip()
                tgt_sent = tgt_line.strip()
                
                if src_sent and tgt_sent:
                    yield (src_sent, tgt_sent)


class MonolingualCorpusReader:
    """
    Reader for monolingual corpora.
    """
    
    def __init__(self, corpus_file: str, encoding: str = "utf-8"):
        """
        Initialize MonolingualCorpusReader.
        
        Args:
            corpus_file: Path to corpus file
            encoding: File encoding
        """
        self.corpus_file = corpus_file
        self.encoding = encoding
        
        logger.info(f"Initialized MonolingualCorpusReader: {corpus_file}")
    
    def read_sentences(self, max_lines: Optional[int] = None) -> List[str]:
        """
        Read sentences from corpus file.
        
        Args:
            max_lines: Maximum number of lines to read (None for all)
            
        Returns:
            List of sentences
        """
        logger.info("Reading monolingual corpus")
        
        sentences = []
        
        with open(self.corpus_file, "r", encoding=self.encoding) as f:
            for i, line in enumerate(f):
                if max_lines and i >= max_lines:
                    break
                
                sentence = line.strip()
                if sentence:
                    sentences.append(sentence)
        
        logger.info(f"Read {len(sentences)} sentences")
        return sentences
    
    def iter_sentences(self) -> Iterator[str]:
        """
        Iterate over sentences (memory efficient).
        
        Yields:
            Sentences
        """
        with open(self.corpus_file, "r", encoding=self.encoding) as f:
            for line in f:
                sentence = line.strip()
                if sentence:
                    yield sentence


class ComparableCorpusReader:
    """
    Reader for comparable corpora (non-parallel but similar domain).
    """
    
    def __init__(
        self,
        source_file: str,
        target_file: str,
        encoding: str = "utf-8"
    ):
        """
        Initialize ComparableCorpusReader.
        
        Args:
            source_file: Path to source language file
            target_file: Path to target language file
            encoding: File encoding
        """
        self.source_file = source_file
        self.target_file = target_file
        self.encoding = encoding
        
        logger.info(f"Initialized ComparableCorpusReader: {source_file} | {target_file}")
    
    def read_documents(
        self,
        max_docs: Optional[int] = None
    ) -> Tuple[List[str], List[str]]:
        """
        Read comparable documents.
        
        Args:
            max_docs: Maximum number of documents to read
            
        Returns:
            Tuple of (source_documents, target_documents)
        """
        logger.info("Reading comparable corpus")
        
        source_docs = []
        target_docs = []
        
        with open(self.source_file, "r", encoding=self.encoding) as f:
            for i, line in enumerate(f):
                if max_docs and i >= max_docs:
                    break
                
                doc = line.strip()
                if doc:
                    source_docs.append(doc)
        
        with open(self.target_file, "r", encoding=self.encoding) as f:
            for i, line in enumerate(f):
                if max_docs and i >= max_docs:
                    break
                
                doc = line.strip()
                if doc:
                    target_docs.append(doc)
        
        logger.info(
            f"Read {len(source_docs)} source and {len(target_docs)} target documents"
        )
        return source_docs, target_docs


def preprocess_text(
    text: str,
    lowercase: bool = True,
    remove_punctuation: bool = False
) -> str:
    """
    Basic text preprocessing.
    
    Args:
        text: Input text
        lowercase: Convert to lowercase
        remove_punctuation: Remove punctuation
        
    Returns:
        Preprocessed text
    """
    if lowercase:
        text = text.lower()
    
    if remove_punctuation:
        import string
        text = text.translate(str.maketrans("", "", string.punctuation))
    
    # Normalize whitespace
    text = " ".join(text.split())
    
    return text


def tokenize(text: str, method: str = "simple") -> List[str]:
    """
    Tokenize text.
    
    Args:
        text: Input text
        method: Tokenization method ('simple', 'nltk')
        
    Returns:
        List of tokens
    """
    if method == "simple":
        return text.split()
    
    elif method == "nltk":
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except ImportError:
            logger.warning("NLTK not available, falling back to simple tokenization")
            return text.split()
    
    return text.split()
