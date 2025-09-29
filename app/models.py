"""Pydantic models for API requests and responses."""

from pydantic import BaseModel, Field
from typing import Optional


class GenerateRequest(BaseModel):
    """Request model for the generate endpoint."""
    
    prompt: str = Field(..., description="The prompt to generate text from", min_length=1)
    max_tokens: Optional[int] = Field(
        default=None, 
        description="Maximum number of tokens to generate",
        ge=1,
        le=2048
    )
    temperature: Optional[float] = Field(
        default=None,
        description="Sampling temperature",
        ge=0.0,
        le=2.0
    )
    provider: Optional[str] = Field(
        default=None,
        description="LLM provider to use: 'local' for GPT4All, 'litellm' for cloud providers",
        pattern="^(local|litellm)$"
    )


class ErrorResponse(BaseModel):
    """Error response model."""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error information")
