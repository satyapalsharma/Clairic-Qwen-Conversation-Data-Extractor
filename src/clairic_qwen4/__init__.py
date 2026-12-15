"""Clairic-Qwen4: System-One Multilingual Contact-Center Transcript Extraction."""

from .calibration import CalibrationStore, SlotCalibrator, expected_calibration_error
from .dataset_builder import AnnotatedTranscriptRecord, SlotDatasetBuilder
from .engine import (
    ClairicQwen4Engine,
    LlamaServerBackend,
    MockSlotBackend,
    RawSlotResponse,
    VLLMOpenAIBackend,
)
from .grammar import SlotConstraint, SlotGrammarCompiler
from .online_ingest import (
    HeuristicSilverLabeler,
    TeacherLLMDistiller,
    adapt_hf_rows,
    rebalance_call_center_events,
)
from .schema import (
    AnchoredEvent,
    IntentHierarchy,
    Taxonomy,
    TranscriptExtractionResult,
    TypedField,
)
from .slots import SLOT_NAMES, SlotOutputParser, SlotPromptBuilder
from .transcript import NormalizedTranscript, TranscriptTurn, normalize_transcript

__all__ = [
    "AnchoredEvent",
    "AnnotatedTranscriptRecord",
    "CalibrationStore",
    "ClairicQwen4Engine",
    "HeuristicSilverLabeler",
    "IntentHierarchy",
    "LlamaServerBackend",
    "MockSlotBackend",
    "NormalizedTranscript",
    "RawSlotResponse",
    "SLOT_NAMES",
    "SlotCalibrator",
    "SlotConstraint",
    "SlotDatasetBuilder",
    "SlotGrammarCompiler",
    "SlotOutputParser",
    "SlotPromptBuilder",
    "Taxonomy",
    "TeacherLLMDistiller",
    "TranscriptExtractionResult",
    "TranscriptTurn",
    "TypedField",
    "VLLMOpenAIBackend",
    "adapt_hf_rows",
    "expected_calibration_error",
    "normalize_transcript",
]
