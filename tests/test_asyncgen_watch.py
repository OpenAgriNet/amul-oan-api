import asyncio
import gc
import logging

from app import asyncgen_watch


def test_logs_a_generator_finalized_mid_await(caplog):
    """The coroutine driving ``__anext__`` is closed, not cancelled, so the
    generator is collected still running, as the prod log line shows."""

    async def suspended():
        await asyncio.sleep(10)
        yield 1

    async def main():
        asyncgen_watch.install()
        step = suspended().__anext__()
        step.send(None)
        step.close()
        del step
        gc.collect()
        await asyncio.sleep(0.01)

    loop = asyncio.new_event_loop()
    loop.set_exception_handler(lambda loop, context: None)  # the aclose failure itself
    with caplog.at_level(logging.WARNING, logger=asyncgen_watch.__name__):
        loop.run_until_complete(main())
    loop.close()
    [record] = [r for r in caplog.records if r.name == asyncgen_watch.__name__]
    assert "suspended" in record.getMessage()
    assert "test_asyncgen_watch.py:13" in record.getMessage()
