"""Advanced text chunking strategies based on 2024 research."""

import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple
from enum import Enum

import tiktoken


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    text: str
    start_pos: int
    end_pos: int
    token_count: int
    chunk_id: int
    overlap_with_previous: int = 0
    overlap_with_next: int = 0
    priority_score: float = 0.0  # For ranking chunks by importance
    semantic_boundary: bool = False  # True if chunk ends at semantic boundary


class ChunkingStrategy(Enum):
    """Available chunking strategies."""

    SLIDING_WINDOW = "sliding_window"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    FIXED_SIZE = "fixed_size"


class BaseChunker(ABC):
    """Abstract base class for text chunkers."""

    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Initialize tokenizer for token counting
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
        except Exception:
            self.tokenizer = None
            self.logger.warning("Could not load tiktoken encoder, using character-based estimation")

    @abstractmethod
    def chunk_text(self, text: str) -> List[Chunk]:
        """Split text into chunks."""
        pass

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Rough estimation: 1 token ≈ 4 characters
            return len(text) // 4

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text before chunking."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove common job posting navigation elements
        navigation_patterns = [
            r'Skip to content.*?Search',
            r'Find talent.*?Find work',
            r'Activity on this job.*?About the client',
            r'Footer.*?Copyright.*?Upwork',
        ]

        for pattern in navigation_patterns:
            text = re.sub(pattern, '', text, flags=re.DOTALL | re.IGNORECASE)

        return text.strip()

    def _calculate_priority_score(self, text: str) -> float:
        """Calculate priority score for a chunk based on content."""
        score = 0.0

        # Job-specific keywords (higher priority)
        job_keywords = [
            'required', 'skills', 'experience', 'budget', 'salary', 'hourly',
            'fixed', 'project', 'duration', 'deadline', 'responsibilities',
            'qualifications', 'requirements', 'developer', 'engineer',
            'designer', 'analyst', 'manager', 'specialist', 'expert'
        ]

        # Count keyword matches
        text_lower = text.lower()
        keyword_matches = sum(1 for keyword in job_keywords if keyword in text_lower)
        score += keyword_matches * 0.1

        # Boost score for monetary amounts
        if re.search(r'\$[\d,]+', text) or re.search(r'\d+\s*(?:USD|EUR|GBP)', text):
            score += 0.3

        # Boost score for time-related information
        if re.search(r'\d+\s*(?:hours?|days?|weeks?|months?)', text):
            score += 0.2

        # Boost score for skill lists
        if re.search(r'(?:skills|technologies|requirements).*?:', text_lower):
            score += 0.3

        return min(score, 1.0)  # Cap at 1.0


class SlidingWindowChunker(BaseChunker):
    """Sliding window chunker with overlap based on 2024 best practices."""

    def chunk_text(self, text: str) -> List[Chunk]:
        """Create overlapping chunks using sliding window approach."""
        text = self._clean_text(text)

        if not text:
            return []

        # If text is short enough, return as single chunk
        if self.count_tokens(text) <= self.chunk_size:
            return [Chunk(
                text=text,
                start_pos=0,
                end_pos=len(text),
                token_count=self.count_tokens(text),
                chunk_id=0,
                priority_score=self._calculate_priority_score(text),
                semantic_boundary=True
            )]

        chunks = []
        current_pos = 0
        chunk_id = 0

        while current_pos < len(text):
            # Calculate chunk end position
            chunk_end = min(current_pos + self._estimate_char_length(self.chunk_size), len(text))

            # Try to break at sentence boundary
            chunk_text = text[current_pos:chunk_end]
            adjusted_end = self._find_sentence_boundary(text, current_pos, chunk_end)

            if adjusted_end > current_pos:
                chunk_end = adjusted_end
                chunk_text = text[current_pos:chunk_end]
                semantic_boundary = True
            else:
                semantic_boundary = False

            # Create chunk
            token_count = self.count_tokens(chunk_text)
            priority_score = self._calculate_priority_score(chunk_text)

            chunk = Chunk(
                text=chunk_text,
                start_pos=current_pos,
                end_pos=chunk_end,
                token_count=token_count,
                chunk_id=chunk_id,
                priority_score=priority_score,
                semantic_boundary=semantic_boundary
            )

            chunks.append(chunk)

            # Calculate next position with overlap
            if chunk_end >= len(text):
                break

            overlap_chars = self._estimate_char_length(self.overlap)
            current_pos = max(current_pos + 1, chunk_end - overlap_chars)
            chunk_id += 1

        # Set overlap information
        for i, chunk in enumerate(chunks):
            if i > 0:
                chunk.overlap_with_previous = self._calculate_overlap(chunks[i-1], chunk)
            if i < len(chunks) - 1:
                chunk.overlap_with_next = self._calculate_overlap(chunk, chunks[i+1])

        self.logger.info(f"Created {len(chunks)} chunks with sliding window strategy")
        return chunks

    def _estimate_char_length(self, token_count: int) -> int:
        """Estimate character length from token count."""
        return token_count * 4  # Rough estimate

    def _find_sentence_boundary(self, text: str, start: int, proposed_end: int) -> int:
        """Find the best sentence boundary near the proposed end."""
        if proposed_end >= len(text):
            return len(text)

        # Look backward for sentence endings
        search_start = max(start, proposed_end - 200)  # Don't look too far back
        search_text = text[search_start:proposed_end + 100]  # Look a bit ahead too

        # Find sentence boundaries (period, exclamation, question mark)
        sentence_endings = []
        for match in re.finditer(r'[.!?]\s+', search_text):
            abs_pos = search_start + match.end()
            if abs_pos <= proposed_end + 50:  # Allow some flexibility
                sentence_endings.append(abs_pos)

        if sentence_endings:
            # Return the closest to proposed_end
            return min(sentence_endings, key=lambda x: abs(x - proposed_end))

        # Fallback: look for paragraph breaks
        for match in re.finditer(r'\n\s*\n', search_text):
            abs_pos = search_start + match.start()
            if search_start < abs_pos <= proposed_end + 50:
                return abs_pos

        # No good boundary found
        return proposed_end

    def _calculate_overlap(self, chunk1: Chunk, chunk2: Chunk) -> int:
        """Calculate character overlap between two chunks."""
        overlap_start = max(chunk1.start_pos, chunk2.start_pos)
        overlap_end = min(chunk1.end_pos, chunk2.end_pos)
        return max(0, overlap_end - overlap_start)


class SemanticChunker(BaseChunker):
    """Semantic chunker that breaks text based on content structure."""

    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        super().__init__(chunk_size, overlap)
        self.section_patterns = [
            # Job posting sections
            r'(?i)(?:job\s+)?(?:description|summary|overview):?',
            r'(?i)(?:requirements?|qualifications?|skills?):?',
            r'(?i)(?:responsibilities|duties|tasks):?',
            r'(?i)(?:budget|compensation|salary|pay):?',
            r'(?i)(?:experience|background):?',
            r'(?i)(?:timeline|deadline|duration):?',
            r'(?i)(?:about\s+(?:the\s+)?(?:company|client|role)):?',
            # Common structural markers
            r'(?i)(?:what\s+we\s+offer):?',
            r'(?i)(?:how\s+to\s+apply):?',
        ]

    def chunk_text(self, text: str) -> List[Chunk]:
        """Create chunks based on semantic boundaries."""
        text = self._clean_text(text)

        if not text:
            return []

        # Find semantic sections
        sections = self._identify_sections(text)

        if not sections:
            # Fallback to sliding window
            chunker = SlidingWindowChunker(self.chunk_size, self.overlap)
            return chunker.chunk_text(text)

        # Group sections into appropriately sized chunks
        chunks = self._group_sections_into_chunks(sections, text)

        self.logger.info(f"Created {len(chunks)} chunks with semantic strategy")
        return chunks

    def _identify_sections(self, text: str) -> List[Tuple[int, int, str]]:
        """Identify semantic sections in the text."""
        sections = []

        # Find section headers
        section_starts = []
        for pattern in self.section_patterns:
            for match in re.finditer(pattern, text):
                section_starts.append((match.start(), match.group()))

        # Sort by position
        section_starts.sort(key=lambda x: x[0])

        # Create sections between headers
        for i, (start, header) in enumerate(section_starts):
            if i < len(section_starts) - 1:
                end = section_starts[i + 1][0]
            else:
                end = len(text)

            section_text = text[start:end].strip()
            if section_text:
                sections.append((start, end, section_text))

        # If no clear sections, create paragraph-based sections
        if not sections:
            paragraphs = text.split('\n\n')
            current_pos = 0
            for paragraph in paragraphs:
                paragraph = paragraph.strip()
                if paragraph:
                    start = current_pos
                    end = current_pos + len(paragraph)
                    sections.append((start, end, paragraph))
                    current_pos = end + 2  # Account for \n\n

        return sections

    def _group_sections_into_chunks(
        self,
        sections: List[Tuple[int, int, str]],
        full_text: str
    ) -> List[Chunk]:
        """Group sections into chunks of appropriate size."""
        chunks = []
        current_chunk_text = ""
        current_start = 0
        chunk_id = 0

        for i, (start, end, section_text) in enumerate(sections):
            section_tokens = self.count_tokens(section_text)
            current_tokens = self.count_tokens(current_chunk_text)

            # If adding this section would exceed chunk size, finalize current chunk
            if current_tokens > 0 and current_tokens + section_tokens > self.chunk_size:
                chunk = self._create_chunk(
                    current_chunk_text,
                    current_start,
                    start,
                    chunk_id
                )
                chunks.append(chunk)

                # Start new chunk
                current_chunk_text = section_text
                current_start = start
                chunk_id += 1

            else:
                # Add section to current chunk
                if current_chunk_text:
                    current_chunk_text += "\n\n" + section_text
                else:
                    current_chunk_text = section_text
                    current_start = start

        # Add final chunk
        if current_chunk_text:
            chunk = self._create_chunk(
                current_chunk_text,
                current_start,
                len(full_text),
                chunk_id
            )
            chunks.append(chunk)

        return chunks

    def _create_chunk(self, text: str, start: int, end: int, chunk_id: int) -> Chunk:
        """Create a chunk with metadata."""
        return Chunk(
            text=text,
            start_pos=start,
            end_pos=end,
            token_count=self.count_tokens(text),
            chunk_id=chunk_id,
            priority_score=self._calculate_priority_score(text),
            semantic_boundary=True
        )


class HybridChunker(BaseChunker):
    """Hybrid chunker combining semantic and sliding window approaches."""

    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        super().__init__(chunk_size, overlap)
        self.semantic_chunker = SemanticChunker(chunk_size, overlap)
        self.sliding_chunker = SlidingWindowChunker(chunk_size, overlap)

    def chunk_text(self, text: str) -> List[Chunk]:
        """Use semantic chunking with sliding window fallback."""
        text = self._clean_text(text)

        if not text:
            return []

        # Try semantic chunking first
        semantic_chunks = self.semantic_chunker.chunk_text(text)

        # If semantic chunking produces reasonable results, use it
        if semantic_chunks and self._evaluate_chunks(semantic_chunks):
            self.logger.info(f"Using semantic chunks: {len(semantic_chunks)} chunks")
            return semantic_chunks

        # Otherwise, fall back to sliding window
        sliding_chunks = self.sliding_chunker.chunk_text(text)
        self.logger.info(f"Using sliding window chunks: {len(sliding_chunks)} chunks")
        return sliding_chunks

    def _evaluate_chunks(self, chunks: List[Chunk]) -> bool:
        """Evaluate if chunks are reasonable quality."""
        if not chunks:
            return False

        # Check if chunks are reasonably sized
        avg_tokens = sum(c.token_count for c in chunks) / len(chunks)
        if avg_tokens < self.chunk_size * 0.3:  # Too small
            return False

        # Check if most chunks end at semantic boundaries
        semantic_chunks = sum(1 for c in chunks if c.semantic_boundary)
        if semantic_chunks / len(chunks) < 0.6:  # Less than 60% semantic
            return False

        return True


# Factory function for creating chunkers
def create_chunker(
    strategy: ChunkingStrategy = ChunkingStrategy.HYBRID,
    chunk_size: int = 800,
    overlap: int = 150,
) -> BaseChunker:
    """Create a chunker with the specified strategy."""
    if strategy == ChunkingStrategy.SLIDING_WINDOW:
        return SlidingWindowChunker(chunk_size, overlap)
    elif strategy == ChunkingStrategy.SEMANTIC:
        return SemanticChunker(chunk_size, overlap)
    elif strategy == ChunkingStrategy.HYBRID:
        return HybridChunker(chunk_size, overlap)
    elif strategy == ChunkingStrategy.FIXED_SIZE:
        return SlidingWindowChunker(chunk_size, 0)  # No overlap for fixed size
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")