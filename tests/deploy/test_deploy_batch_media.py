import asyncio
import httpx
import pytest
from fastapi import FastAPI
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from swift.pipelines.infer.deploy import SwiftDeploy


def make_deploy(engine):
    deploy = object.__new__(SwiftDeploy)
    deploy.args = SimpleNamespace(
        api_key=None,
        served_model_name='test',
        model_suffix='test',
        owned_by='swift',
        adapter_mapping={},
        max_logprobs=20,
        get_request_config=lambda: None,
        log_interval=0,
    )
    deploy.app = FastAPI()
    deploy.infer_kwargs = {}
    deploy.infer_engine = object()
    deploy.infer_async = engine
    deploy._register_app()
    deploy._install_auth_middleware()
    return deploy


def make_client(deploy):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=deploy.app, raise_app_exceptions=False),
        base_url='http://testserver',
    )


async def _test_batch_failure_keeps_sibling_media():
    slow_started = asyncio.Event()
    fail_now = asyncio.Event()
    release_slow = asyncio.Event()
    slow_done = asyncio.Event()
    captured = []
    media_at_read = []

    async def engine(request, config):
        path = Path(request.images[0])
        captured.append(path)
        if request.messages[0]['content'] == 'bad':
            await slow_started.wait()
            fail_now.set()
            raise RuntimeError('intentional model error')
        slow_started.set()
        await release_slow.wait()
        media_at_read.append(path.read_bytes() if path.exists() else None)
        slow_done.set()
        return 'ok'

    deploy = make_deploy(engine)
    reqs = [{
        'messages': [{
            'role': 'user',
            'content': content
        }],
        'images': ['https://example.com/image.jpg'],
    } for content in ('bad', 'slow')]
    async with make_client(deploy) as client:
        with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'test-media'):
            request_task = asyncio.create_task(client.post('/infer/', json={'infer_requests': reqs}))
            try:
                await asyncio.wait_for(fail_now.wait(), timeout=2)
                done, _ = await asyncio.wait({request_task}, timeout=.1)
                completed_before_sibling = request_task in done
            finally:
                release_slow.set()
                await asyncio.wait_for(slow_done.wait(), timeout=2)
            response = await asyncio.wait_for(request_task, timeout=2)

    print('batch:', 'response_status=', response.status_code, 'early_response=', completed_before_sibling,
          'sibling_media=', media_at_read, 'files_left=', sum(path.exists() for path in captured))
    assert response.status_code == 500
    assert media_at_read == [b'test-media']
    assert not completed_before_sibling
    assert all(not path.exists() for path in captured)


def test_batch_failure_keeps_sibling_media():
    asyncio.run(_test_batch_failure_keeps_sibling_media())


def batch(*contents):
    return {
        'infer_requests': [{
            'messages': [{
                'role': 'user',
                'content': name
            }],
            'images': ['https://example.com/image.jpg']
        } for name in contents]
    }


def test_batch_child_cancel_keeps_sibling_media():

    async def run():
        ready = asyncio.Event()
        release = asyncio.Event()
        child_cancel = asyncio.Event()
        done = asyncio.Event()
        paths = []
        observed = []

        async def engine(req, config):
            p = Path(req.images[0])
            paths.append(p)
            if req.messages[0]['content'] == 'cancel':
                await ready.wait()
                child_cancel.set()
                raise asyncio.CancelledError()
            ready.set()
            await release.wait()
            observed.append(p.exists())
            done.set()
            return 'ok'

        async with make_client(make_deploy(engine)) as client:
            with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'media'):
                task = asyncio.create_task(client.post('/infer/', json=batch('cancel', 'slow')))
                try:
                    await asyncio.wait_for(child_cancel.wait(), 2)
                    completed, _ = await asyncio.wait({task}, timeout=.1)
                finally:
                    release.set()
                    await asyncio.wait_for(done.wait(), 2)
                cancelled = False
                try:
                    await asyncio.wait_for(task, 2)
                except asyncio.CancelledError:
                    cancelled = True
        print('child-cancel:', 'cancelled=', cancelled, 'early=', bool(completed), 'sibling_read=', observed)
        assert cancelled and not completed and observed == [True]
        assert not any(p.exists() for p in paths)

    asyncio.run(run())


def client_for(engine):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=make_deploy(engine).app, raise_app_exceptions=True),
        base_url='http://testserver',
    )


def test_error_order_and_slow_sibling():

    async def run():
        start = asyncio.Event()
        entered = asyncio.Event()
        release = asyncio.Event()
        paths = []
        reads = []
        first_error = ValueError('first raised, second input')
        later_error = RuntimeError('later raised, first input')

        async def engine(req, config):
            name = req.messages[0]['content']
            path = Path(req.images[0])
            paths.append(path)
            if name == 'error-first':
                await start.wait()
                entered.set()
                raise first_error
            if name == 'slow':
                start.set()
                await release.wait()
                reads.append(path.exists())
                return 'ok'
            await release.wait()
            raise later_error

        async with client_for(engine) as c:
            with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'media'):
                task = asyncio.create_task(c.post('/infer/', json=batch('error-later', 'error-first', 'slow')))
                await asyncio.wait_for(entered.wait(), 2)
                done, _ = await asyncio.wait({task}, timeout=.1)
                release.set()
                with pytest.raises(ValueError) as exc:
                    await task
                assert exc.value is first_error
                await asyncio.sleep(0)
                print('ordered error:', 'early=', bool(done), 'media=', reads)
                assert not done and reads == [True]
        assert not any(p.exists() for p in paths)

    asyncio.run(run())


def test_repeated_parent_cancel_drains_child_before_cleanup():

    async def run():
        started = asyncio.Event()
        cleanup_started = asyncio.Event()
        cleanup_release = asyncio.Event()
        paths = []
        reads = []

        async def engine(req, config):
            path = Path(req.images[0])
            paths.append(path)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await cleanup_release.wait()
                reads.append(path.exists())

        async with client_for(engine) as c:
            with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'media'):
                task = asyncio.create_task(c.post('/infer/', json=batch('slow')))
                await asyncio.wait_for(started.wait(), 2)
                task.cancel()
                await asyncio.wait_for(cleanup_started.wait(), 2)
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                await asyncio.sleep(0)
                pending = not task.done()
                cleanup_release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
                print('repeated caller cancel:', 'pending=', pending, 'media=', reads)
                assert pending and reads == [True]
        assert not any(p.exists() for p in paths)

    asyncio.run(run())


def test_parent_cancel_while_draining_failed_batch():

    async def run():
        started = asyncio.Event()
        first_failed = asyncio.Event()
        release = asyncio.Event()
        cleanup = asyncio.Event()
        cleanup_release = asyncio.Event()
        paths = []
        reads = []

        async def engine(req, config):
            name = req.messages[0]['content']
            path = Path(req.images[0])
            paths.append(path)
            if name == 'bad':
                await started.wait()
                first_failed.set()
                raise ValueError('model failed')
            started.set()
            try:
                await release.wait()
            finally:
                cleanup.set()
                await cleanup_release.wait()
                reads.append(path.exists())

        async with client_for(engine) as c:
            with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'media'):
                task = asyncio.create_task(c.post('/infer/', json=batch('bad', 'slow')))
                try:
                    await asyncio.wait_for(first_failed.wait(), 2)
                    done, _ = await asyncio.wait({task}, timeout=.1)
                    if done:
                        with pytest.raises(ValueError):
                            await task
                        pytest.fail('failure returned before sibling')
                    task.cancel()
                    await asyncio.wait_for(cleanup.wait(), 2)
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                finally:
                    release.set()
                    cleanup_release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
        print('caller cancel during drain:', reads)
        assert reads == [True]
        assert not any(p.exists() for p in paths)

    asyncio.run(run())


@pytest.mark.parametrize('names', [[], ['single'], ['first', 'second']])
def test_success_order_and_cleanup(names):

    async def run():
        paths = []

        async def engine(req, config):
            path = Path(req.images[0])
            paths.append(path)
            assert path.read_bytes() == b'media'
            if req.messages[0]['content'] == 'first':
                await asyncio.sleep(.02)
            return req.messages[0]['content']

        async with client_for(engine) as c:
            with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'media'):
                response = await c.post('/infer/', json=batch(*names))
                assert response.status_code == 200
                assert response.json() == names
        assert all(not p.exists() for p in paths)

    asyncio.run(run())


def test_single_failure_preserves_exception_and_removes_media():

    async def run():
        error = RuntimeError('single request failed')
        paths = []

        async def engine(req, config):
            path = Path(req.images[0])
            paths.append(path)
            assert path.exists()
            raise error

        async with client_for(engine) as c:
            with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', return_value=b'media'):
                with pytest.raises(RuntimeError) as exc:
                    await c.post('/infer/', json=batch('single'))
                assert exc.value is error
        assert paths and not any(p.exists() for p in paths)

    asyncio.run(run())


def test_materialization_failure_prevents_inference_and_releases_prepared_media():

    async def run():
        paths = []
        calls = []
        original = SwiftDeploy._materialize_media

        def materialize(*args, **kwargs):
            path = original(*args, **kwargs)
            paths.append(Path(path))
            return path

        async def engine(req, config):
            calls.append(req)
            return 'ok'

        error = RuntimeError('second media lookup failed')
        async with client_for(engine) as c:
            with patch.object(SwiftDeploy, '_materialize_media', staticmethod(materialize)):
                with patch('swift.pipelines.infer.deploy.SafeUrlFetcher.read', side_effect=[b'media', error]):
                    with pytest.raises(RuntimeError) as exc:
                        await c.post('/infer/', json=batch('first', 'second'))
                    assert exc.value is error
        assert not calls and paths and not any(p.exists() for p in paths)

    asyncio.run(run())
