"""Job data schemas using Pydantic."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class BudgetInfo(BaseModel):
    """Budget information for a job posting."""

    type: Literal["fixed", "hourly", "range"] = Field(
        description="Type of budget: fixed price, hourly rate, or range"
    )
    min: Optional[float] = Field(
        default=None,
        description="Minimum budget amount"
    )
    max: Optional[float] = Field(
        default=None,
        description="Maximum budget amount"
    )
    currency: str = Field(
        default="USD",
        description="Currency code (USD, EUR, etc.)"
    )


class Metadata(BaseModel):
    """Metadata about the parsing process."""

    model_used: str = Field(description="Name of the model used for parsing")
    processing_time: float = Field(description="Time taken to process in seconds")
    chunks_processed: int = Field(description="Number of text chunks processed")
    confidence: float = Field(
        default=0.0,
        description="Confidence score (0.0 to 1.0)"
    )
    strategy: str = Field(
        default="llm",
        description="Extraction strategy used (llm, small_llm, rules, partial)"
    )
    chunk_size: int = Field(description="Size of text chunks used")
    overlap: int = Field(description="Overlap between chunks")
    fallback_reason: Optional[str] = Field(
        default=None,
        description="Reason why fallback strategy was used (if applicable)"
    )


class JobData(BaseModel):
    """Complete job posting data structure."""

    title: Optional[str] = Field(
        default=None,
        description="Job title or position name"
    )
    description: Optional[str] = Field(
        default=None,
        description="Job description or summary"
    )
    skills: Optional[List[str]] = Field(
        default=None,
        description="Required skills and technologies"
    )
    budget: Optional[BudgetInfo] = Field(
        default=None,
        description="Budget information"
    )
    experience_level: Optional[Literal["Entry", "Intermediate", "Expert"]] = Field(
        default=None,
        description="Required experience level"
    )
    duration: Optional[str] = Field(
        default=None,
        description="Project duration or timeline"
    )
    proposals_count: Optional[int] = Field(
        default=None,
        description="Number of proposals received"
    )
    posted_time: Optional[str] = Field(
        default=None,
        description="When the job was posted"
    )
    location: Optional[str] = Field(
        default=None,
        description="Job location or remote work preference"
    )
    company: Optional[str] = Field(
        default=None,
        description="Company or client name"
    )
    metadata: Metadata = Field(description="Parsing metadata")

    def to_dict(self) -> dict:
        """Convert to dictionary, excluding None values."""
        return self.model_dump(exclude_none=True)

    def get_confidence_score(self) -> float:
        """Get overall confidence score for the extraction."""
        return self.metadata.confidence

    def is_complete(self) -> bool:
        """Check if extraction contains core required fields."""
        core_fields = [self.title, self.description, self.skills]
        return all(field is not None for field in core_fields)