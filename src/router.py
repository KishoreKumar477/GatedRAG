from opentelemetry import trace

tracer = trace.get_tracer(__name__)

COMPLEX_KEYWORDS = {"compare", "analyze", "synthesize", "audit", "tradeoff", "across", "why", "impact"}


def select_model_route(query: str, chunk_count: int) -> dict[str, str]:
    """Routes simple lookups to fast tier-1 local models and multi-hop reasoning to tier-2."""
    with tracer.start_as_current_span("router.classify_query") as span:
        tokens = set(query.lower().split())
        is_complex = len(query) > 140 or bool(tokens & COMPLEX_KEYWORDS) or chunk_count >= 4

        if is_complex:
            route = {
                "tier": "tier2_reasoning",
                "model": "qwen3.5:9b",
                "reason": "multi_hop_or_analytical_query",
            }
        else:
            route = {
                "tier": "tier1_fast",
                "model": "gemma3:4b",
                "reason": "direct_factual_lookup",
            }

        span.set_attribute("router.tier", route["tier"])
        span.set_attribute("router.model", route["model"])
        span.set_attribute("router.reason", route["reason"])
        return route
