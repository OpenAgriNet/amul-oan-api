"""Optional correlation-only telemetry for committed BPP retrieval snapshots.

Sampling is deterministic on the same Beckn IDs as the provider. This module
never searches, changes the tool output, or sends model requests.
"""
import hashlib
import json
import math
import os

LINK_VERSION = "beckn-tool-evidence.v1"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_rows(rows):
    return sha(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))


def selection_link(query, result, selected_items, rendered_output, sampling_rate=1):
    """Record the complete provider catalog and the actual app-selected subset."""
    context = result.get("context") or {}
    catalog = (result.get("message") or {}).get("catalog") or {}
    providers = catalog.get("providers") or catalog.get("bpp/providers") or []
    items = [item for provider in providers for item in provider.get("items", [])]

    def row(item):
        descriptor = item.get("descriptor") or {}
        tags = {}
        for group in item.get("tags") or []:
            if "code" in group and "value" in group:
                tags[group["code"]] = group["value"]
            code = (group.get("descriptor") or {}).get("code")
            if code and "value" in group:
                tags[code] = group["value"]
            for member in group.get("list") or []:
                code = member.get("code") or (member.get("descriptor") or {}).get("code")
                if code and "value" in member:
                    tags[code] = member["value"]
        return [
            item["id"], descriptor.get("name", "Document"),
            descriptor.get("long_desc") or descriptor.get("short_desc") or descriptor.get("name", ""),
            tags.get("source", ""),
        ]

    rows = [row(item) for item in items]
    selected = [row(item) for item in selected_items]
    return {
        "version": LINK_VERSION,
        "transaction_id": context.get("transaction_id"),
        "message_id": context.get("message_id"),
        "bpp_id": context.get("bpp_id"),
        "query": query,
        "provider_catalog_sha256": digest_rows(rows),
        "selected_catalog_ids": [r[0] for r in selected],
        "selected_text_sha256": [sha(r[2]) for r in selected],
        "tool_output_sha256": sha(rendered_output),
        "sampling": {
            "rate": sampling_rate, "unit": "beckn_search_call",
            "key": "transaction_id+message_id", "consumer_must_not_resample": True,
        },
    }


def emit_retrieval_link(query, result, selected_items, rendered_output):
    """Best-effort child observation of the current tool; disabled by default."""
    if os.environ.get("RETRIEVAL_AUDIT_LINK_ENABLED", "").lower() not in ("1", "true", "yes"):
        return
    try:
        context = result.get("context") or {}
        transaction = context.get("transaction_id")
        message = context.get("message_id")
        if not isinstance(transaction, str) or not transaction or not isinstance(message, str) or not message:
            return
        rate = float(os.environ.get("RETRIEVAL_AUDIT_SAMPLE_RATE", ".05"))
        if not math.isfinite(rate) or not 0 <= rate <= 1:
            return
        key = json.dumps([transaction, message], ensure_ascii=False, separators=(",", ":"))
        value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") / (1 << 32)
        if value >= rate:
            return
        from app.observability import start_observation

        with start_observation(
            "retrieval_provider_selection_v1",
            output=selection_link(query, result, selected_items, rendered_output, sampling_rate=rate),
            metadata={
                "audit_only": True, "sampling_rate": rate,
                "sampling_unit": "beckn_search_call", "consumer_must_not_resample": True,
            },
        ):
            pass
    except Exception:
        # Telemetry failure must not change or retry a successful tool response.
        return
