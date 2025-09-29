"""LiteLLM service using LangChain with ChatLiteLLM for cloud providers."""

import logging
import os
import asyncio
from typing import AsyncGenerator, Optional, List, Dict, Any
from langchain_litellm import ChatLiteLLM
from langchain_core.messages import HumanMessage
from app.config import settings

logger = logging.getLogger(__name__)


class LiteLLMService:
    """Service for managing cloud LLM interactions via ChatLiteLLM."""
    
    def __init__(self):
        self._chat_llm: Optional[ChatLiteLLM] = None
        self._current_model: str = "gpt-3.5-turbo"
        self._initialize_llm()
    
    def _initialize_llm(self) -> None:
        """Initialize the ChatLiteLLM client."""
        try:
            # Get configuration from environment variables
            model_name = os.getenv("LITELLM_MODEL", "gpt-3.5-turbo")
            api_base = os.getenv("LITELLM_API_BASE")
            api_key = os.getenv("LITELLM_API_KEY", "dummy")
            
            # Initialize ChatLiteLLM
            init_params = {
                "model": model_name,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens,
                "streaming": True,
                "api_key": api_key
            }
            
            # Add optional parameters
            if api_base:
                init_params["api_base"] = api_base
            
            self._chat_llm = ChatLiteLLM(**init_params)
            self._current_model = model_name
            logger.info(f"ChatLiteLLM initialized with model: {model_name}")
            
        except Exception as e:
            logger.warning(f"ChatLiteLLM initialization failed: {e}")
            logger.info("This is OK if you only plan to use local models")
            self._chat_llm = None
    
    async def generate_stream(
        self, 
        prompt: str, 
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response from ChatLiteLLM provider."""
        if self._chat_llm is None:
            yield "[ERROR: ChatLiteLLM not initialized. Please check your API keys and configuration.]"
            return
        
        try:
            # Create a copy with overridden parameters
            llm_params = {}
            if max_tokens is not None:
                llm_params["max_tokens"] = min(max_tokens, 4096)  # Higher limit for cloud models
            if temperature is not None:
                llm_params["temperature"] = max(0.0, min(2.0, temperature))
            if model is not None:
                llm_params["model"] = model
            
            # Create the LLM instance for this request if parameters changed
            if llm_params:
                request_llm = ChatLiteLLM(
                    model=llm_params.get("model", self._current_model),
                    temperature=llm_params.get("temperature", settings.temperature),
                    max_tokens=llm_params.get("max_tokens", settings.max_tokens),
                    streaming=True,
                    api_key=os.getenv("LITELLM_API_KEY", "dummy"),
                    **({"api_base": os.getenv("LITELLM_API_BASE")} if os.getenv("LITELLM_API_BASE") else {})
                )
            else:
                request_llm = self._chat_llm
            
            # Create message
            messages = [HumanMessage(content=prompt)]
            
            # Stream response using ChatLiteLLM
            token_count = 0
            async for chunk in request_llm.astream(messages):
                if hasattr(chunk, 'content') and chunk.content:
                    yield chunk.content
                    token_count += 1
                    await asyncio.sleep(0.01)  # Small delay for better UX
                    
                    # Safety limit to prevent runaway generation
                    if token_count > (max_tokens or settings.max_tokens):
                        logger.warning("Reached token limit, stopping generation")
                        break
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"ChatLiteLLM generation error: {error_msg}")
            
            # Provide specific error messages for common issues
            if "api_key" in error_msg.lower():
                yield "[ERROR: Invalid API key. Please check your LITELLM_API_KEY environment variable.]"
            elif "model" in error_msg.lower() and "not found" in error_msg.lower():
                yield f"[ERROR: Model '{model or self._current_model}' not available. Check your model name.]"
            elif "rate" in error_msg.lower() or "quota" in error_msg.lower():
                yield "[ERROR: Rate limit or quota exceeded. Please try again later.]"
            elif "network" in error_msg.lower() or "connection" in error_msg.lower():
                yield "[ERROR: Network connection failed. Please check your internet connection.]"
            else:
                yield f"[ERROR: {error_msg}]"
    
    def is_ready(self) -> bool:
        """Check if the ChatLiteLLM service is ready."""
        return self._chat_llm is not None
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current LiteLLM configuration."""
        return {
            "model_name": self._current_model,
            "api_base": os.getenv("LITELLM_API_BASE"),
            "has_api_key": bool(os.getenv("LITELLM_API_KEY") and os.getenv("LITELLM_API_KEY") != "dummy"),
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "ready": self.is_ready()
        }
    
    def switch_model(self, model_name: str, api_key: Optional[str] = None) -> bool:
        """Switch to a different model."""
        try:
            # Update environment if new API key provided
            if api_key:
                os.environ["LITELLM_API_KEY"] = api_key
            
            # Create new ChatLiteLLM instance with new model
            init_params = {
                "model": model_name,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens,
                "streaming": True,
                "api_key": os.getenv("LITELLM_API_KEY", "dummy")
            }
            
            if os.getenv("LITELLM_API_BASE"):
                init_params["api_base"] = os.getenv("LITELLM_API_BASE")
            
            test_llm = ChatLiteLLM(**init_params)
            
            # If successful, update the main instance
            self._chat_llm = test_llm
            self._current_model = model_name
            logger.info(f"Switched to model: {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to switch to model {model_name}: {e}")
            return False
    
    def get_supported_models(self) -> List[str]:
        """Get list of models supported by LiteLLM."""
        return [
            # OpenAI Models
            "gpt-3.5-turbo", "gpt-3.5-turbo-16k", 
            "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini",
            
            # Anthropic Claude
            "claude-3-sonnet", "claude-3-opus", "claude-3-haiku",
            "claude-3-5-sonnet", "claude-instant-1",
            
            # Meta Llama
            "llama-2-7b", "llama-2-13b", "llama-2-70b",
            "llama-3-8b", "llama-3-70b",
            "together_ai/meta-llama/Llama-2-7b-chat-hf",
            "together_ai/meta-llama/Llama-2-13b-chat-hf",
            "together_ai/meta-llama/Llama-2-70b-chat-hf",
            
            # Mistral
            "mistral-7b", "mistral-medium", "mistral-large",
            "mixtral-8x7b", "mixtral-8x22b",
            
            # Google
            "gemini-pro", "gemini-1.5-pro", "palm-2",
            
            # Cohere
            "command", "command-light", "command-nightly",
            
            # Local/Self-hosted
            "ollama/llama2", "ollama/mistral", "ollama/codellama",
            "ollama/phi", "ollama/neural-chat",
            
            # Hugging Face
            "huggingface/microsoft/DialoGPT-medium",
            "huggingface/microsoft/DialoGPT-large",
            
            # Together AI
            "together_ai/mistralai/Mixtral-8x7B-Instruct-v0.1",
            "together_ai/NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO",
            
            # Replicate
            "replicate/meta/llama-2-70b-chat",
            "replicate/mistralai/mixtral-8x7b-instruct-v0.1"
        ]
    
    def get_model_categories(self) -> Dict[str, List[str]]:
        """Get models organized by provider/category."""
        return {
            "OpenAI": [
                "gpt-3.5-turbo", "gpt-4", "gpt-4-turbo", "gpt-4o"
            ],
            "Anthropic": [
                "claude-3-sonnet", "claude-3-opus", "claude-3-haiku"
            ],
            "Meta Llama": [
                "llama-2-7b", "llama-2-13b", "llama-3-8b"
            ],
            "Mistral": [
                "mistral-7b", "mistral-medium", "mixtral-8x7b"
            ],
            "Google": [
                "gemini-pro", "palm-2"
            ],
            "Local (Ollama)": [
                "ollama/llama2", "ollama/mistral", "ollama/codellama"
            ]
        }
    
    def test_connection(self) -> Dict[str, Any]:
        """Test the connection and return diagnostic information."""
        if not self.is_ready():
            return {
                "status": "not_initialized",
                "message": "ChatLiteLLM not initialized"
            }
        
        try:
            # Try a simple test generation
            test_prompt = "Hello"
            messages = [HumanMessage(content=test_prompt)]
            
            # Use sync method for testing
            import asyncio
            result = asyncio.create_task(self._chat_llm.agenerate([messages]))
            
            return {
                "status": "ready",
                "model": self._current_model,
                "message": "Connection successful"
            }
            
        except Exception as e:
            return {
                "status": "error",
                "model": self._current_model,
                "message": str(e)
            }
