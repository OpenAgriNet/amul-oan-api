import asyncio

from app.core.cache import IdleClosingPool


class _Conn:
    def __init__(self):
        self.closed = False

    def should_reconnect(self):
        return False

    async def disconnect(self, nowait=False):
        self.closed = True

    async def re_auth(self):  # called by redis-py's release event listener
        pass

    async def connect(self):
        pass

    async def can_read_destructive(self):
        return False


def _pool(idle_timeout=300.0):
    return IdleClosingPool(idle_timeout=idle_timeout, max_connections=4, timeout=1)


def test_release_closes_connections_idle_past_the_timeout():
    async def run():
        pool = _pool(idle_timeout=0.05)
        old, fresh = _Conn(), _Conn()
        pool._in_use_connections.update({old, fresh})
        await pool.release(old)
        await asyncio.sleep(0.1)
        await pool.release(fresh)
        assert old.closed and old not in pool._available_connections
        assert not fresh.closed and pool._available_connections == [fresh]

    asyncio.run(run())


def test_cancelled_release_still_returns_the_connection():
    # A release cancelled while another task holds the pool lock must not leave
    # the connection counted as in use (that slot would be lost for good).
    async def run():
        pool = _pool()
        conn = _Conn()
        pool._in_use_connections.add(conn)
        async with pool._condition:
            task = asyncio.create_task(pool.release(conn))
            await asyncio.sleep(0)
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert not pool._in_use_connections
        assert pool._available_connections == [conn]

    asyncio.run(run())


def test_release_hands_the_connection_to_a_waiting_command():
    async def run():
        pool = IdleClosingPool(idle_timeout=300.0, max_connections=1, timeout=1)
        conn = _Conn()
        pool._in_use_connections.add(conn)
        waiter = asyncio.create_task(pool.get_connection())
        await asyncio.sleep(0.01)
        assert not waiter.done()
        await pool.release(conn)
        assert await asyncio.wait_for(waiter, 0.5) is conn

    asyncio.run(run())

