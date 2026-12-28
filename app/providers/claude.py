"""The real LLM: Claude, through the official Anthropic SDK."""

import logging

import anthropic

from app.providers.base import LLMResult, ProviderError

logger = logging.getLogger("uvicorn.error")


class ClaudeProvider:
    name = "claude"

    def __init__(
        self, client: anthropic.AsyncAnthropic, model: str, max_tokens: int
    ) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    async def complete(self, prompt: str, system: str | None = None) -> LLMResult:
        try:
            # The SDK already retries temporary failures, so we do not write a retry loop.
            message = await self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system if system else anthropic.omit,
                # Low effort: less hidden thinking, so cheaper and faster for short Q&A.
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": prompt}],
            )
        # Most specific first. Clients get a short message; details go to our log.
        except anthropic.APITimeoutError as error:
            raise ProviderError("The LLM took too long to answer", 504) from error
        except anthropic.APIConnectionError as error:
            raise ProviderError("Could not reach the LLM") from error
        except anthropic.RateLimitError as error:
            raise ProviderError(
                "The LLM is rate limited, try again later", 503
            ) from error
        except anthropic.APIStatusError as error:
            logger.error(
                "Claude returned HTTP %s: %s", error.status_code, error.message
            )
            raise ProviderError("The LLM returned an error") from error
        except anthropic.AnthropicError as error:
            logger.error("Claude call failed: %s", error)
            raise ProviderError("The LLM is not configured correctly") from error

        # A reply is a list of blocks and may start with a "thinking" block,
        # so select text blocks by type instead of taking the first one.
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResult(
            text=text,
            model=self.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            stop_reason=message.stop_reason or "unknown",
        )

    async def aclose(self) -> None:
        await self.client.close()
