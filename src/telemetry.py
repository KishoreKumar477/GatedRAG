import time
from contextlib import contextmanager
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from src.config import settings


def setup_telemetry(app: FastAPI) -> trace.Tracer:
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "deployment.environment": settings.app_env,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    FastAPIInstrumentor.instrument_app(app)
    AsyncPGInstrumentor().instrument()
    return trace.get_tracer(__name__)


@contextmanager
def record_llm_metrics(
    tracer: trace.Tracer,
    span_name: str,
    model: str,
    tenant_id: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
):
    start = time.perf_counter()
    with tracer.start_as_current_span(span_name) as span:
        span.set_attribute("llm.model_name", model)
        span.set_attribute("tenant.id", tenant_id)
        yield span
        elapsed_ms = (time.perf_counter() - start) * 1000
        span.set_attribute("llm.latency_ms", round(elapsed_ms, 2))
        span.set_attribute("llm.token_count.prompt", input_tokens)
        span.set_attribute("llm.token_count.completion", output_tokens)
        span.set_attribute("llm.cost_usd", cost_usd)