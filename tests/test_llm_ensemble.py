"""
Tests for LLMEnsemble in openevolve.llm.ensemble
"""

import unittest
from unittest.mock import patch

from openevolve.config import LLMModelConfig
from openevolve.llm.ensemble import LLMEnsemble


class TestLLMEnsemble(unittest.TestCase):
    def test_weighted_sampling(self):
        models = [
            LLMModelConfig(name="a", weight=0.0),
            LLMModelConfig(name="b", weight=1.0),
        ]
        ensemble = LLMEnsemble(models)
        # Should always sample model 'b'
        for _ in range(10):
            self.assertEqual(ensemble._sample_model().model, "b")

        models = [
            LLMModelConfig(name="a", weight=0.3),
            LLMModelConfig(name="b", weight=0.3),
            LLMModelConfig(name="c", weight=0.3),
        ]
        ensemble = LLMEnsemble(models)
        # Should sample both models. Track sampled models in a set
        sampled_models = set()
        for _ in range(1000):
            sampled_models.add(ensemble._sample_model().model)
            # Cancel once we have both models
            if len(sampled_models) == len(models):
                break
        self.assertEqual(len(sampled_models), len(models))

    @patch("openevolve.llm.ensemble.AnthropicLLM")
    @patch("openevolve.llm.ensemble.OpenAILLM")
    def test_anthropic_model_detection(self, mock_openai_class, mock_anthropic_class):
        """Test that Anthropic models are correctly detected and instantiated"""
        models = [
            LLMModelConfig(name="gpt-4", weight=0.5, api_base="https://api.openai.com/v1"),
            LLMModelConfig(
                name="claude-3-5-sonnet-20241022",
                weight=0.5,
                api_base="https://api.anthropic.com/v1",
            ),
        ]

        ensemble = LLMEnsemble(models)

        # Check that both classes were called
        mock_openai_class.assert_called_once()
        mock_anthropic_class.assert_called_once()

        # Check that we have 2 models in the ensemble
        self.assertEqual(len(ensemble.models), 2)

    @patch("openevolve.llm.ensemble.OpenAILLM")
    def test_default_to_openai(self, mock_openai_class):
        """Test that models without explicit api_base default to OpenAI"""
        models = [LLMModelConfig(name="some-model", weight=1.0)]

        ensemble = LLMEnsemble(models)

        # Should use OpenAI by default
        mock_openai_class.assert_called_once()
        self.assertEqual(len(ensemble.models), 1)


if __name__ == "__main__":
    unittest.main()
