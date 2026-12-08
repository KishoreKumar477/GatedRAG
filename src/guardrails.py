from opentelemetry import trace
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_anonymizer import AnonymizerEngine

tracer = trace.get_tracer(__name__)

_analyzer: AnalyzerEngine | None = None
_anonymizer: AnonymizerEngine | None = None

TARGET_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
    "IP_ADDRESS",
]


def _get_presidio() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    global _analyzer, _anonymizer
    if _analyzer is None:
        nlp_engine = SpacyNlpEngine(
            models=[{"lang_code": "en", "model_name": "en_core_web_sm"}]
        )
        _analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    if _anonymizer is None:
        _anonymizer = AnonymizerEngine()
    return _analyzer, _anonymizer


def redact_pii(text: str, stage: str = "input") -> tuple[str, list[str]]:
    """Detects and masks sensitive PII entities while emitting OpenTelemetry span attributes."""
    with tracer.start_as_current_span(f"guardrails.presidio_{stage}") as span:
        if not text.strip():
            span.set_attribute("guardrails.pii_count", 0)
            return text, []

        analyzer, anonymizer = _get_presidio()
        results = analyzer.analyze(text=text, entities=TARGET_ENTITIES, language="en")
        detected_types = sorted({r.entity_type for r in results})

        span.set_attribute("guardrails.pii_count", len(results))
        span.set_attribute("guardrails.pii_types", ",".join(detected_types))

        if not results:
            return text, []

        anonymized = anonymizer.anonymize(text=text, analyzer_results=results)
        return anonymized.text, detected_types
