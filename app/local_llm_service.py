"""Local LLM service using LangChain with GPT4All."""

import logging
import asyncio
from typing import AsyncGenerator, Optional
from langchain_community.llms import GPT4All
from langchain_core.callbacks.base import AsyncCallbackHandler
from langchain_core.outputs import LLMResult
from app.config import settings

logger = logging.getLogger(__name__)


class LocalStreamingCallbackHandler(AsyncCallbackHandler):
    """Async callback handler for streaming local LLM responses."""
    
    def __init__(self):
        super().__init__()
        self.tokens = []
        self.finished = False
        self._lock = asyncio.Lock()
    
    async def on_llm_new_token(self, token: str, **kwargs) -> None:
        """Handle new token generation."""
        async with self._lock:
            self.tokens.append(token)
    
    async def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """Handle LLM completion."""
        async with self._lock:
            self.finished = True
    
    async def on_llm_error(self, error: BaseException, **kwargs) -> None:
        """Handle LLM errors."""
        async with self._lock:
            self.tokens.append(f"[ERROR: {str(error)}]")
            self.finished = True


class LocalLLMService:
    """Service for managing local GPT4All LLM interactions."""
    
    def __init__(self):
        self._llm: Optional[GPT4All] = None
        self._initialize_llm()
    
    def _initialize_llm(self) -> None:
        """Initialize the local GPT4All LLM."""
        try:
            init_params = {
                "model": settings.model_name,
                "temp": settings.temperature,
                "max_tokens": settings.max_tokens,
                "streaming": True,
                "verbose": settings.debug
            }
            
            # Only add model_path if it's specified
            if settings.model_path:
                init_params["model_path"] = settings.model_path
            
            self._llm = GPT4All(**init_params)
            logger.info(f"Local GPT4All LLM initialized with model: {settings.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize local LLM: {e}")
            self._llm = None
    
    async def generate_stream(
        self, 
        prompt: str, 
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response from local GPT4All."""
        if self._llm is None:
            yield "[ERROR: Local LLM not initialized]"
            return
        
        callback_handler = LocalStreamingCallbackHandler()
        
        # Override settings if provided
        llm_copy = self._llm
        if max_tokens is not None:
            llm_copy.max_tokens = min(max_tokens, 2048)
        if temperature is not None:
            llm_copy.temp = temperature
        
        try:
            # Start generation task
            generation_task = asyncio.create_task(
                self._run_generation(llm_copy, prompt, callback_handler)
            )
            
            # Stream tokens as they become available
            last_token_count = 0
            while not callback_handler.finished:
                await asyncio.sleep(0.01)
                
                async with callback_handler._lock:
                    current_tokens = len(callback_handler.tokens)
                    
                    for i in range(last_token_count, current_tokens):
                        yield callback_handler.tokens[i]
                    
                    last_token_count = current_tokens
            
            await generation_task
            
        except Exception as e:
            logger.error(f"Local LLM generation error: {e}")
            
            # Fallback to simple generation if streaming fails
            try:
                logger.info("Falling back to simple generation...")
                response = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._llm.invoke(prompt)
                )
                
                # Simulate streaming by yielding words
                words = response.split()
                for i, word in enumerate(words):
                    if i == 0:
                        yield word
                    else:
                        yield f" {word}"
                    await asyncio.sleep(0.05)
                    
            except Exception as fallback_error:
                logger.error(f"Fallback generation failed: {fallback_error}")
                yield f"[ERROR: {str(e)}]"
    
    async def _run_generation(self, llm, prompt: str, callback_handler: LocalStreamingCallbackHandler):
        """Run local LLM generation in an async context."""
        try:
            # Try async generation first
            try:
                await llm.agenerate([prompt], callbacks=[callback_handler])
            except (AttributeError, NotImplementedError):
                # Fallback to sync in thread
                await asyncio.get_event_loop().run_in_executor(
                    None, 
                    lambda: llm.generate([prompt], callbacks=[callback_handler])
                )
        except Exception as e:
            await callback_handler.on_llm_error(e)
    
    def is_ready(self) -> bool:
        """Check if the local LLM is ready."""
        return self._llm is not None
    
    def get_model_info(self) -> dict:
        """Get information about the local model."""
        return {
            "model_name": settings.model_name,
            "model_path": settings.model_path,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "ready": self.is_ready()
        }
    
    def reload_model(self) -> bool:
        """Reload the local model (useful for configuration changes)."""
        logger.info("Reloading local LLM...")
        self._llm = None
        self._initialize_llm()
        return self.is_ready()
