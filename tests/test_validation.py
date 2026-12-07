import unittest
from typing import get_args, get_type_hints

from src.contracts import AnswerStatus, ErrorStatus, RagAnswer, Response, Source
from src.security.validation import Validator


class ValidationContracts(unittest.TestCase):
    def test_model_statuses_exclude_application_errors(self):
        self.assertEqual(set(get_args(AnswerStatus)), {"ANSWERABLE", "UNANSWERABLE"})
        self.assertEqual(set(get_args(ErrorStatus)), {"FORMAT_ERROR", "INVALID_ACTION", "TOOL_ERROR"})
        self.assertEqual(get_type_hints(RagAnswer)["status"], AnswerStatus)
        self.assertEqual(get_type_hints(Response)["status"], AnswerStatus | ErrorStatus)

    def test_local_ids_are_distinct_from_public_sources(self):
        self.assertEqual(get_type_hints(RagAnswer)["sources"], tuple[int, ...])
        resolved = get_type_hints(Validator.resolve_sources)["return"]
        self.assertEqual(resolved, tuple[Source, ...])
        self.assertEqual(resolved, get_type_hints(Response)["sources"])
