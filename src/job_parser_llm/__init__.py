"""
Job Parser LLM - Extract structured information from job postings using LLMs.

This library provides a simple interface for parsing job postings and extracting
structured information like title, skills, budget, and experience requirements.
"""

from .parser import parse_job, JobParser
from .schemas.job import JobData, BudgetInfo, Metadata

__version__ = "0.1.0"
__all__ = ["parse_job", "JobParser", "JobData", "BudgetInfo", "Metadata"]