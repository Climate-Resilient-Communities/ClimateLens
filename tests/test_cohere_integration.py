import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import climatelens.evaluation.cohere_integration as cohere_rep

# Skip all tests if heavy deps aren't installed
try:
    import cohere
    import pandas as pd
    from bertopic import BERTopic
    from bertopic.representation import Cohere, MaximalMarginalRelevance

    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False


@unittest.skipUnless(
    DEPS_AVAILABLE, "Heavy dependencies (bertopic, cohere, pandas) not available."
)
class TestCohereRepresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load sample data for local testing
        cls.docs = []
        sample_files = [
            "data/climate_twitter_sample.csv",
            "data/filtered_anticonsumption_comments.csv",
        ]
        for file_path in sample_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                text_col = [
                    col for col in df.columns if "text" in col.lower() or "comment" in col.lower()
                ]
                if text_col:
                    cls.docs.extend(df[text_col[0]].dropna().tolist())

        if not cls.docs:
            raise unittest.SkipTest("No sample data found. Ensure CSVs are in data/ directory.")

    def test_missing_api_key(self):
        # Test that integration returns None when API key is missing.
        with patch.dict(os.environ, {}, clear=True):
            # Re-import or reload the module to pick up the empty env
            import importlib

            importlib.reload(cohere_rep)
            self.assertIsNone(cohere_rep.cohere_model)

    def test_invalid_api_key(self):
        # Test that a wrong API key raises an error during initialization or use.
        with patch.dict(os.environ, {"COHERE_API_KEY": "invalid_key_123"}):
            import importlib

            importlib.reload(cohere_rep)

            # The client creation itself might not fail, but the API call will.
            # We can test the model creation and then expect an exception on fit.
            model = cohere_rep.cohere_model
            if model is not None:
                topic_model = BERTopic(representation_model=model, verbose=True)
                with self.assertRaises(Exception):
                    topic_model.fit_transform(self.docs)

    def test_successful_label_generation(self):
        # Test that a valid API key produces topic labels.
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            self.skipTest("COHERE_API_KEY not set in environment.")

        # Import the module after ensuring env is set
        import importlib

        importlib.reload(cohere_rep)

        model = cohere_rep.cohere_model
        if model is None:
            self.fail("Cohere model failed to initialize despite API key being present.")

        topic_model = BERTopic(representation_model=model, verbose=True)
        topics, _ = topic_model.fit_transform(self.docs)

        # Check that topics were generated and have labels
        self.assertGreater(len(set(topics)), 1, "Should generate multiple topics.")

        # Check that the representation (label) is not empty
        topic_info = topic_model.get_topic_info()
        self.assertIn("Representation", topic_info.columns)
        # Ensure the top label isn't just empty or the default c-TF-IDF
        self.assertTrue(any(len(str(rep)) > 0 for rep in topic_info["Representation"].head(3)))


def test_missing_api_key(self):
    # Test that integration returns None when API key is missing.
    with patch.dict(os.environ, {}, clear=True):
        # Key fix: prevent load_dotenv from reading the .env file
        with patch("dotenv.load_dotenv", return_value=False):
            import importlib

            importlib.reload(cohere_rep)
            importlib.reload(cohere_rep)
            self.assertIsNone(cohere_rep.cohere_model)
