"""FastAPI application with streaming LLM endpoint."""

import logging
from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from typing import AsyncGenerator
import json

from app.models import GenerateRequest, ErrorResponse
from app.llm_service import llm_service
from app.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan events."""
    # Startup
    logger.info("Starting FastAPI LLM application")
    if not llm_service.is_ready():
        logger.warning("LLM service not ready - some endpoints may fail")
    yield
    # Shutdown
    logger.info("Shutting down FastAPI LLM application")


# Create FastAPI app
app = FastAPI(
    title="LangChain Lite LLM API",
    description="FastAPI application with streaming LLM support using LangChain and GPT4All",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files removed - using Vite UI on port 3000


def verify_llm_ready():
    """Dependency to verify LLM service is ready."""
    if not llm_service.is_ready():
        raise HTTPException(
            status_code=503,
            detail="LLM service is not available. Please check the model configuration."
        )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    provider_status = llm_service.get_provider_status()
    return {
        "status": "healthy",
        "llm_ready": llm_service.is_ready(),
        "providers": provider_status
    }


@app.post("/generate")
async def generate_text(
    request: GenerateRequest,
    _: None = Depends(verify_llm_ready)
):
    """
    Generate streaming text response from the LLM.
    
    Returns a streaming response with Server-Sent Events format.
    Each chunk contains: data: {"token": "..."}\n\n
    """
    try:
        logger.info(f"Generating response for prompt: {request.prompt[:50]}...")
        
        async def generate_stream() -> AsyncGenerator[str, None]:
            """Generate streaming response with SSE format."""
            try:
                async for token in llm_service.generate_stream(
                    prompt=request.prompt,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    provider=request.provider
                ):
                    # Format as Server-Sent Events
                    data = json.dumps({"token": token})
                    yield f"data: {data}\n\n"
                
                # Send completion signal
                yield f"data: {json.dumps({'done': True})}\n\n"
                
            except Exception as e:
                logger.error(f"Error during streaming: {e}")
                error_data = json.dumps({"error": str(e)})
                yield f"data: {error_data}\n\n"
        
        return StreamingResponse(
            generate_stream(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Content-Type": "text/plain; charset=utf-8"
            }
        )
        
    except Exception as e:
        logger.error(f"Error in generate endpoint: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate response: {str(e)}"
        )


@app.get("/providers")
async def get_providers():
    """Get available LLM providers and supported models."""
    return {
        "providers": llm_service.get_provider_status(),
        "litellm_supported_models": llm_service.get_litellm_supported_models(),
        "usage": {
            "local": "Use local GPT4All model (default)",
            "litellm": "Use cloud providers via LiteLLM (requires API keys)"
        }
    }


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "LangChain Lite LLM API with Multi-Provider Support",
        "ui_info": {
            "frontend": "Vite-based UI available at http://localhost:3000",
            "setup": "Run 'cd ui && npm run dev' to start the frontend"
        },
        "endpoints": {
            "health": "/health",
            "providers": "/providers", 
            "generate": "/generate (POST)",
            "docs": "/docs"
        },
        "providers": llm_service.get_provider_status(),
        "ready": llm_service.is_ready()
    }

@app.get("/api")
async def api_info():
    """API information endpoint."""
    return {
        "message": "LangChain Lite LLM API with Multi-Provider Support",
        "endpoints": {
            "health": "/health",
            "providers": "/providers",
            "generate": "/generate (POST)",
            "docs": "/docs"
        },
        "providers": llm_service.get_provider_status(),
        "ready": llm_service.is_ready()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info" if not settings.debug else "debug"
    )
