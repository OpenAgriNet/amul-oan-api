from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
# JSON lines on stdout for every logger, before anything else logs (LOG_LEVEL, LOG_FORMAT).
from app import logging_setup

logging_setup.configure(settings.log_level, settings.log_format, settings.environment)
from contextlib import asynccontextmanager
from app.tasks.scheme_scheduler import start_scheme_scheduler, stop_scheme_scheduler
from app.tasks.telemetry_queue import start_telemetry_worker, stop_telemetry_worker
# Imported before the routers so the cold import order matches the cycle-safety
# regression test (worker module is side-effect-free; see farmer_refresh_worker).
from app.tasks.farmer_refresh_worker import start_farmer_refresh_worker, stop_farmer_refresh_worker
from app.tasks.cattle_listings_refresher import (
    start_cattle_listings_refresher,
    stop_cattle_listings_refresher,
)
# P2 health poller: active LB /health probe feeding the per-endpoint breaker.
# start_/stop_ are no-ops unless HEALTH_POLLER_ENABLED (flag-off boot is untouched).
from app.tasks.health_poller import start_health_poller, stop_health_poller
# Heat-alert retention worker: a no-op unless WEBHOOK_DB_URL is set.
from app.tasks.webhook_cleanup_worker import (
    start_webhook_cleanup_worker,
    stop_webhook_cleanup_worker,
)
from app.services import heat_alert_call, outbound_call

# Configure observability (Langfuse + pydantic-ai instrumentation) before router
# imports that pull in agents, tools, and voice/chat pipelines.
import app.observability  # noqa: F401, E402
from app import debug_view  # noqa: E402

# The dev UI's Debug panel: on dev and previews that ask for it, chat turns' spans are
# kept too (app/debug_view.py). A no-op anywhere else.
debug_view.install()

# Import all routers
from app.routers import chat, transcribe, suggestions, tts, health, auth, user, telemetry, beckn, webhooks, ui_flags, agui
import logging

logger = logging.getLogger("main")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan events for startup and shutdown"""
    # Startup
    logger.info("startup", extra={"event": "app_startup", "debug": settings.debug})
    from app import asyncgen_watch
    asyncgen_watch.install()
    # Every supported private-data and booking tool now requires the callback
    # bridge. Refuse a superficially healthy deployment that cannot complete a
    # tool transaction.
    from agents.tools.beckn.operations import validate_beckn_startup_configuration
    validate_beckn_startup_configuration()
    # Load prompt templates into memory (no disk I/O at request time)
    from helpers.utils import load_prompt_templates
    load_prompt_templates(settings.base_dir / "assets" / "prompts")
    # Unified LLM pipeline (the only model-selection path): synthesize/validate the
    # config, structurally validate its active execution plans, and publish it.
    # Invalid configuration raises BootRefused and blocks startup.
    from app.llm_core import runtime as _llm_runtime
    try:
        _llm_runtime.configure()
    except _llm_runtime.BootRefused:  # intentional hard-gate — must NOT be swallowed
        raise
    except Exception as _llm_exc:  # pragma: no cover - defensive
        logger.error("llm_core configure skipped", exc_info=True, extra={"event": "llm_core_configure_failed"})
    await start_telemetry_worker()
    await start_scheme_scheduler()
    await start_farmer_refresh_worker()
    await start_cattle_listings_refresher()
    await start_health_poller()
    await start_webhook_cleanup_worker()
    await heat_alert_call.recover()
    from app import metrics as _metrics
    await _metrics.start_pool_sampler()
    yield
    # Shutdown
    await _metrics.stop_pool_sampler()
    await outbound_call.cancel_scheduled()
    await stop_webhook_cleanup_worker()
    await stop_health_poller()
    await stop_cattle_listings_refresher()
    await stop_farmer_refresh_worker()
    await stop_scheme_scheduler()
    from app.core.cache import close_redis
    await close_redis()  # after every Redis user above; the telemetry worker doesn't use it
    await stop_telemetry_worker()
    logger.info("shutdown", extra={"event": "app_shutdown"})

# Disable API docs in production to avoid exposing full API surface
_docs_enabled = settings.environment != "production"

# Create FastAPI app with settings
app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    description="AI-powered Voice Assistant API for Agricultural Support",
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)

# Add CORS middleware with enhanced settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=settings.allowed_credentials,
    allow_methods=settings.allowed_methods,
    allow_headers=settings.allowed_headers,
    # The chat response's trace id, which a browser client may read only when exposed.
    expose_headers=["X-Trace-Id", "X-Chat-Format"],
)

# Request latency and status per route, outermost so it sees every response.
from app.metrics import RequestMetricsMiddleware  # noqa: E402

app.add_middleware(RequestMetricsMiddleware)
# Request id + one access line per request; added last so it is the outermost
# user middleware and sees every response and exception.
app.add_middleware(logging_setup.RequestLogMiddleware)


@app.get("/")
async def root():
    """Root endpoint with app information"""
    return {
        "app": settings.app_name,
        "environment": settings.environment,
        "debug": settings.debug,
        "api_prefix": settings.api_prefix
    }

@app.get("/metrics")
def metrics(request: Request):
    """Prometheus exposition for the unified LLM pipeline (plain text, no auth,
    scraped internally). render() is a no-op safe stub when prometheus_client is
    absent, so this route works whether or not the dependency is installed.

    Prometheus scrapes the pod directly; a request that came through the ingress
    carries X-Forwarded-For / X-Real-IP and gets a 404, so internal endpoint names
    stay inside the cluster. Sync, so render()'s file reads run off the event loop."""
    if "x-forwarded-for" in request.headers or "x-real-ip" in request.headers:
        return Response(status_code=404)
    from app import metrics as _metrics
    body, content_type = _metrics.render()
    return Response(content=body, media_type=content_type)

# Include all routers with API prefix from settings
app.include_router(auth.router, prefix=settings.api_prefix)  # Auth router (no auth required)
app.include_router(chat.router, prefix=settings.api_prefix)
app.include_router(agui.router, prefix=settings.api_prefix)
app.include_router(transcribe.router, prefix=settings.api_prefix)
app.include_router(suggestions.router, prefix=settings.api_prefix)
app.include_router(tts.router, prefix=settings.api_prefix)
app.include_router(user.router, prefix=settings.api_prefix)
app.include_router(health.router, prefix=settings.api_prefix)
app.include_router(beckn.router, prefix=settings.api_prefix)
app.include_router(ui_flags.router, prefix=settings.api_prefix)
# Partner heat-alert ingest (POST /api/webhooks/alerts). Fails closed with 503
# until WEBHOOK_SHARED_TOKEN and WEBHOOK_DB_URL are set.
app.include_router(webhooks.router, prefix=settings.api_prefix)
# Keep telemetry path compatible with existing frontend calls:
# /observability-service/action/data/v3/telemetry
app.include_router(telemetry.router)

if settings.voice_route_enabled:
    # Imported only when on, so a chat deployment never loads the voice stack.
    from app.routers import voice

    app.include_router(voice.router, prefix=settings.api_prefix)

if settings.test_cases_route_enabled:
    from app.routers import evals, test_cases

    app.include_router(test_cases.router, prefix=settings.api_prefix)
    # Run results for the same screen, read-only.
    app.include_router(evals.router, prefix=settings.api_prefix)

if debug_view.active():
    # Dev and previews only (DEBUG_VIEW_ENABLED with ENVIRONMENT=development).
    from app.routers import debug

    app.include_router(debug.router, prefix=settings.api_prefix)
