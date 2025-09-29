"""Unified LLM service that orchestrates local and cloud providers."""

import logging
from typing import AsyncGenerator, Optional, Dict, Any
from app.local_llm_service import LocalLLMService
from app.litellm_service import LiteLLMService

logger = logging.getLogger(__name__)


class LLMService:
    """Unified service for managing both local and cloud LLM providers."""
    
    def __init__(self):
        self.local_service = LocalLLMService()
        self.litellm_service = LiteLLMService()
        self._current_provider = "local"  # Default to local
        
        # Log initialization status
        self._log_initialization_status()
    
    def _log_initialization_status(self) -> None:
        """Log the status of all providers."""
        local_ready = self.local_service.is_ready()
        litellm_ready = self.litellm_service.is_ready()
        
        logger.info(f"LLM Service initialized:")
        logger.info(f"  - Local (GPT4All): {'✅ Ready' if local_ready else '❌ Not Ready'}")
        logger.info(f"  - LiteLLM (Cloud): {'✅ Ready' if litellm_ready else '❌ Not Ready'}")
        
        if not local_ready and not litellm_ready:
            logger.warning("⚠️  No LLM providers are ready!")
        elif local_ready and not litellm_ready:
            logger.info("💡 Only local provider available. Set LITELLM_API_KEY for cloud access.")
        elif not local_ready and litellm_ready:
            logger.info("💡 Only cloud provider available. Check local model configuration.")
        else:
            logger.info("🎉 Both local and cloud providers are ready!")
    
    def set_provider(self, provider: str = "local") -> bool:
        """
        Set the active LLM provider.
        
        Args:
            provider: "local" for GPT4All, "litellm" for cloud providers
            
        Returns:
            bool: True if provider is available and set successfully
        """
        if provider == "local" and self.local_service.is_ready():
            self._current_provider = "local"
            logger.info("Switched to local GPT4All provider")
            return True
        elif provider == "litellm" and self.litellm_service.is_ready():
            self._current_provider = "litellm"
            logger.info("Switched to ChatLiteLLM provider")
            return True
        else:
            logger.warning(f"Provider '{provider}' not available")
            return False
    
    async def generate_stream(
        self, 
        prompt: str, 
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """
        Generate streaming response from the specified or current provider.
        
        Args:
            prompt: Text prompt for generation
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-2.0)
            provider: Provider to use ("local" or "litellm")
            model: Specific model name (for litellm provider)
        """
        # Switch provider if requested
        target_provider = provider or self._current_provider
        
        if provider and provider != self._current_provider:
            if not self.set_provider(provider):
                yield f"[ERROR: Provider '{provider}' not available]"
                return
        
        # Route to appropriate provider
        try:
            if target_provider == "local":
                async for token in self.local_service.generate_stream(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature
                ):
                    yield token
                    
            elif target_provider == "litellm":
                async for token in self.litellm_service.generate_stream(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    model=model
                ):
                    yield token
                    
            else:
                yield f"[ERROR: Unknown provider '{target_provider}']"
                
        except Exception as e:
            logger.error(f"Generation error with provider '{target_provider}': {e}")
            yield f"[ERROR: Generation failed with {target_provider} provider: {str(e)}]"
    
    def is_ready(self) -> bool:
        """Check if at least one LLM provider is ready."""
        return self.local_service.is_ready() or self.litellm_service.is_ready()
    
    def get_provider_status(self) -> Dict[str, Any]:
        """Get comprehensive status of all available providers."""
        local_info = self.local_service.get_model_info()
        litellm_info = self.litellm_service.get_model_info()
        
        return {
            "current_provider": self._current_provider,
            "local_ready": self.local_service.is_ready(),
            "litellm_ready": self.litellm_service.is_ready(),
            "local_model": local_info.get("model_name") if self.local_service.is_ready() else None,
            "litellm_model": litellm_info.get("model_name") if self.litellm_service.is_ready() else None,
            "available_providers": [
                provider for provider, ready in [
                    ("local", self.local_service.is_ready()),
                    ("litellm", self.litellm_service.is_ready())
                ] if ready
            ],
            "details": {
                "local": local_info,
                "litellm": litellm_info
            }
        }
    
    def get_litellm_supported_models(self) -> Dict[str, Any]:
        """Get models supported by LiteLLM organized by category."""
        if not self.litellm_service.is_ready():
            return {
                "available": False,
                "message": "LiteLLM service not initialized"
            }
        
        return {
            "available": True,
            "categories": self.litellm_service.get_model_categories(),
            "all_models": self.litellm_service.get_supported_models(),
            "current_model": self.litellm_service._current_model
        }
    
    def switch_litellm_model(self, model_name: str, api_key: Optional[str] = None) -> Dict[str, Any]:
        """Switch LiteLLM to a different model."""
        if not self.litellm_service.is_ready():
            return {
                "success": False,
                "message": "LiteLLM service not initialized"
            }
        
        success = self.litellm_service.switch_model(model_name, api_key)
        
        return {
            "success": success,
            "message": f"{'Successfully' if success else 'Failed to'} switch to {model_name}",
            "current_model": self.litellm_service._current_model if success else None
        }
    
    def reload_local_model(self) -> Dict[str, Any]:
        """Reload the local GPT4All model."""
        success = self.local_service.reload_model()
        
        return {
            "success": success,
            "message": f"{'Successfully' if success else 'Failed to'} reload local model",
            "model_info": self.local_service.get_model_info()
        }
    
    def get_diagnostics(self) -> Dict[str, Any]:
        """Get comprehensive diagnostic information."""
        return {
            "overall_status": "ready" if self.is_ready() else "not_ready",
            "provider_status": self.get_provider_status(),
            "local_diagnostics": {
                "ready": self.local_service.is_ready(),
                "model_info": self.local_service.get_model_info()
            },
            "litellm_diagnostics": {
                "ready": self.litellm_service.is_ready(),
                "model_info": self.litellm_service.get_model_info(),
                "connection_test": self.litellm_service.test_connection() if self.litellm_service.is_ready() else None
            }
        }


# Global service instance
llm_service = LLMService()