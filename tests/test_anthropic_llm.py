"""
Tests for AnthropicLLM in openevolve.llm.anthropic
"""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from openevolve.config import LLMModelConfig
from openevolve.llm.anthropic import AnthropicLLM


class TestAnthropicLLM(unittest.TestCase):
    def setUp(self):
        # Create a mock model config
        self.model_cfg = LLMModelConfig(
            name="claude-3-5-sonnet-20241022",
            api_key="test-key",
            system_message="You are a helpful assistant",
            temperature=0.7,
            top_p=0.95,
            max_tokens=1000,
            timeout=30,
            retries=3,
            retry_delay=1,
        )

    @patch("openevolve.llm.anthropic.AsyncAnthropic")
    def test_initialization(self, mock_anthropic_class):
        """Test that AnthropicLLM initializes correctly"""
        # Create the LLM instance
        llm = AnthropicLLM(self.model_cfg)

        # Check that the client was created with correct parameters
        mock_anthropic_class.assert_called_once_with(api_key="test-key", timeout=30)

        # Check that attributes are set correctly
        self.assertEqual(llm.model, "claude-3-5-sonnet-20241022")
        self.assertEqual(llm.temperature, 0.7)
        self.assertEqual(llm.top_p, 0.95)
        self.assertEqual(llm.max_tokens, 1000)

    @patch("openevolve.llm.anthropic.AsyncAnthropic")
    def test_generate(self, mock_anthropic_class):
        """Test the generate method"""
        # Create a mock client
        mock_client = MagicMock()
        mock_anthropic_class.return_value = mock_client

        # Create a mock response
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Generated response")]

        # Make the create method return an async mock
        async def async_create(**kwargs):
            return mock_response

        mock_client.messages.create = AsyncMock(side_effect=async_create)

        # Create the LLM instance
        llm = AnthropicLLM(self.model_cfg)

        # Test generate
        async def test_async():
            result = await llm.generate("Test prompt")
            self.assertEqual(result, "Generated response")

            # Check that the API was called correctly
            mock_client.messages.create.assert_called_once()
            call_args = mock_client.messages.create.call_args[1]
            self.assertEqual(call_args["model"], "claude-3-5-sonnet-20241022")
            self.assertEqual(call_args["system"], "You are a helpful assistant")
            self.assertEqual(call_args["messages"], [{"role": "user", "content": "Test prompt"}])
            self.assertEqual(call_args["temperature"], 0.7)
            self.assertEqual(call_args["top_p"], 0.95)
            self.assertEqual(call_args["max_tokens"], 1000)

        asyncio.run(test_async())

    @patch("openevolve.llm.anthropic.AsyncAnthropic")
    def test_generate_with_context(self, mock_anthropic_class):
        """Test the generate_with_context method"""
        # Create a mock client
        mock_client = MagicMock()
        mock_anthropic_class.return_value = mock_client

        # Create a mock response
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Generated response with context")]

        # Make the create method return an async mock
        async def async_create(**kwargs):
            return mock_response

        mock_client.messages.create = AsyncMock(side_effect=async_create)

        # Create the LLM instance
        llm = AnthropicLLM(self.model_cfg)

        # Test generate_with_context
        async def test_async():
            messages = [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ]
            result = await llm.generate_with_context("Custom system message", messages)
            self.assertEqual(result, "Generated response with context")

            # Check that the API was called correctly
            mock_client.messages.create.assert_called_once()
            call_args = mock_client.messages.create.call_args[1]
            self.assertEqual(call_args["system"], "Custom system message")
            self.assertEqual(call_args["messages"], messages)

        asyncio.run(test_async())

    @patch("openevolve.llm.anthropic.AsyncAnthropic")
    def test_retry_on_error(self, mock_anthropic_class):
        """Test that the LLM retries on errors"""
        # Create a mock client
        mock_client = MagicMock()
        mock_anthropic_class.return_value = mock_client

        # Create a mock response for successful call
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Success after retry")]

        # Make the create method fail twice then succeed
        call_count = 0

        async def async_create(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("API Error")
            return mock_response

        mock_client.messages.create = AsyncMock(side_effect=async_create)

        # Create the LLM instance
        llm = AnthropicLLM(self.model_cfg)

        # Test that it retries and eventually succeeds
        async def test_async():
            result = await llm.generate("Test prompt")
            self.assertEqual(result, "Success after retry")
            self.assertEqual(mock_client.messages.create.call_count, 3)

        asyncio.run(test_async())

    @patch("openevolve.llm.anthropic.AsyncAnthropic")
    def test_all_retries_fail(self, mock_anthropic_class):
        """Test that the LLM raises error after all retries fail"""
        # Create a mock client
        mock_client = MagicMock()
        mock_anthropic_class.return_value = mock_client

        # Make the create method always fail
        async def async_create(**kwargs):
            raise Exception("API Error")

        mock_client.messages.create = AsyncMock(side_effect=async_create)

        # Create the LLM instance
        llm = AnthropicLLM(self.model_cfg)

        # Test that it raises after all retries
        async def test_async():
            with self.assertRaises(Exception) as context:
                await llm.generate("Test prompt")
            self.assertEqual(str(context.exception), "API Error")
            # Should try 4 times total (1 initial + 3 retries)
            self.assertEqual(mock_client.messages.create.call_count, 4)

        asyncio.run(test_async())


if __name__ == "__main__":
    unittest.main()
