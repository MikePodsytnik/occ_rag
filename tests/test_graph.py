import unittest
from typing import get_type_hints

from src.agent.graph import Assistant
from src.agent.state import AgentState
from src.config import Settings
from src.contracts import Response
from src.models.occ_rag import Generator
from src.security.validation import Validator


class GraphContracts(unittest.TestCase):
    def test_context_is_shared_by_generation_and_citation_resolution(self):
        context = get_type_hints(AgentState)["context"]
        for operation in (Generator.generate, Validator.validate_answer, Validator.resolve_sources):
            self.assertEqual(get_type_hints(operation)["context"], context)

    def test_final_response_and_limits(self):
        self.assertIs(get_type_hints(Assistant.run)["return"], Response)
        self.assertEqual(get_type_hints(AgentState)["response"], Response | None)
        settings = Settings()
        self.assertEqual((settings.max_attempts, settings.max_tool_calls), (3, 6))
