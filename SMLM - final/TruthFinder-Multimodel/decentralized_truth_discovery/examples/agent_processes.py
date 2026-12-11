"""Local transport for source agents and single-candidate model inference."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_for_jobs
from functools import partial
import gc
import multiprocessing
from multiprocessing.connection import wait
import sys
from time import monotonic
import traceback


def _serve_models(connection):
    with connection:
        model = None
        loaded = None
        while True:
            try:
                model_type, settings, operation, data_error, arguments = connection.recv()
            except EOFError:
                return
            try:
                key = model_type, settings
                if key != loaded:
                    if model is not None:
                        model = loaded = None
                        gc.collect()
                        torch = sys.modules.get("torch")
                        if torch is not None and torch.cuda.is_initialized():
                            torch.cuda.empty_cache()
                    model = model_type(*settings)
                    loaded = key
                response = "ok", getattr(model, operation)(*arguments)
            except Exception as exc:
                if data_error is not None and isinstance(exc, data_error):
                    response = "candidate", str(exc)
                else:
                    response = "error", traceback.format_exc()
            try:
                connection.send(response)
            except (BrokenPipeError, EOFError):
                return
            finally:
                del arguments, response


class ModelClient:
    def __init__(self, connection, queue, timeout):
        self.connection = connection
        self.queue = queue
        self.timeout = timeout
        self.failure = None

    def _infer(self, model_type, settings, operation, data_error, arguments):
        if self.failure is not None:
            raise RuntimeError(self.failure)
        try:
            self.connection.send((model_type, settings, operation, data_error, arguments))
            if not self.connection.poll(self.timeout):
                raise TimeoutError(f"{model_type.__name__}.{operation} exceeded {self.timeout:g}s.")
            status, result = self.connection.recv()
        except (EOFError, OSError) as exc:
            self.connection.close()
            self.failure = f"Model inference connection failed during {operation}: {exc}"
            raise RuntimeError(self.failure) from exc
        if status == "candidate":
            raise data_error(result)
        if status == "error":
            self.failure = f"Model inference failed during {operation}:\n{result}"
            raise RuntimeError(self.failure)
        return result

    def __call__(self, model_type, settings, operation, data_error, *arguments):
        return self.queue.submit(self._infer, model_type, settings, operation, data_error, arguments).result()

    def image_for(self, extractor):
        settings = (extractor.clip_model_name, extractor.chart_model_name, extractor.device,
                    extractor.local_files_only)
        return partial(self, type(extractor), settings, "infer", None)

    def audio_for(self, extractor, data_error):
        settings = extractor.checkpoint, extractor.device
        return partial(self, type(extractor), settings, "embedding", data_error)


def _dispatch(connection, executor, max_workers, nodes, operation, arguments):
    remaining = iter(arguments.items())
    pending = {}
    errors = {}

    def submit_next():
        item = next(remaining, None)
        if item is not None:
            source, args = item
            pending[executor.submit(getattr(nodes[source], operation), *args)] = source

    for _ in range(max_workers):
        submit_next()
    while pending:
        ready, _ = wait_for_jobs(pending, return_when=FIRST_COMPLETED)
        while ready:
            job = ready.pop()
            source = pending.pop(job)
            try:
                result = job.result()
            except Exception:
                errors[source] = traceback.format_exc()
                connection.send(("progress", source))
            else:
                connection.send(("result", (source, result)))
                del result
            del job
            submit_next()
    for source in arguments:
        if source in errors:
            batch = f"Batch {arguments[source][0]}, " if operation in ("extract", "score") else ""
            raise RuntimeError(f"{batch}source {source}, {operation}:\n{errors[source]}")


def _serve_sources(connection, models, factory, max_workers, timeout):
    with (connection, models, ThreadPoolExecutor(max_workers=max_workers) as workers,
          ThreadPoolExecutor(max_workers=1) as model_queue):
        inference = ModelClient(models, model_queue, timeout)
        nodes = {}
        while True:
            try:
                operation, arguments = connection.recv()
            except EOFError:
                return
            try:
                if operation == "start":
                    nodes = {source: factory(source, inference) for source in arguments}
                else:
                    _dispatch(connection, workers, max_workers, nodes, operation, arguments)
                connection.send(("done", None))
                del arguments
            except (BrokenPipeError, EOFError):
                return
            except Exception:
                connection.send(("error", traceback.format_exc()))
                del arguments


class SourceRuntime:
    def __init__(self, factory, *, workers, model_timeout=900, idle_timeout=3600):
        self.factory = factory
        self.workers = workers
        self.model_timeout = model_timeout
        self.idle_timeout = idle_timeout
        self.sources = ()
        self.connection = None
        self.source_process = self.model_process = None

    def __enter__(self):
        context = multiprocessing.get_context("spawn")
        self.connection, sources = context.Pipe()
        model_client, models = context.Pipe()
        try:
            with sources, model_client, models:
                self.model_process = context.Process(target=_serve_models, args=(models,), name="model-inference")
                self.model_process.start()
                self.source_process = context.Process(
                    target=_serve_sources,
                    args=(sources, model_client, self.factory, self.workers, self.model_timeout),
                    name="source-agents",
                )
                self.source_process.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def start(self, sources):
        sources = tuple(sources)
        if self.sources != sources:
            self._exchange("start", sources)
            self.sources = sources

    def _exchange(self, operation, arguments):
        processes = self.source_process, self.model_process
        last_source = None
        results = {}
        try:
            self.connection.send((operation, arguments))
            while True:
                ready = wait([self.connection, *(process.sentinel for process in processes)], self.idle_timeout)
                for process in processes:
                    if process.sentinel in ready:
                        raise RuntimeError(f"{process.name} exited during {operation} (exit code {process.exitcode}).")
                if self.connection not in ready:
                    raise RuntimeError(f"No source progress for {self.idle_timeout:g}s during {operation} "
                                       f"(last completed source: {last_source}).")
                status, result = self.connection.recv()
                if status == "progress":
                    last_source = result
                elif status == "result":
                    last_source, value = result
                    results[last_source] = value
                elif status == "error":
                    raise RuntimeError(result)
                else:
                    return {source: results[source] for source in arguments} if operation != "start" else None
        except (EOFError, OSError) as exc:
            raise RuntimeError(f"Source runtime connection failed during {operation}.") from exc

    def exchange(self, operation, arguments_by_source):
        return self._exchange(operation, arguments_by_source) if arguments_by_source else {}

    def reset(self):
        self.exchange("reset", dict.fromkeys(self.sources, ()))

    def close(self):
        if self.connection is not None:
            self.connection.close()
        deadline = monotonic() + 5.0
        for process in (self.source_process, self.model_process):
            if process is None:
                continue
            if process.pid is not None:
                process.join(max(0.0, deadline - monotonic()))
                if process.is_alive():
                    process.terminate()
                    process.join(2)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
        self.connection = self.source_process = self.model_process = None
        self.sources = ()
