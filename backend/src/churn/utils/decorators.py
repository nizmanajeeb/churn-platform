"""Function decorators for profiling execution time and logging invocations."""

import functools
import logging
import time
from typing import Any, Callable

logger = logging.getLogger("churn.utils")


def timed(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator that records and logs execution duration of a function.

    Useful for profiling pipeline stages (data ingestion, cleaning, feature engineering,
    model training, and evaluation).
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        func_name = func.__qualname__
        logger.info(f"Starting stage: [{func_name}]")
        try:
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start_time
            logger.info(f"Completed stage: [{func_name}] in {elapsed:.3f}s")
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            logger.error(f"Failed stage: [{func_name}] after {elapsed:.3f}s: {exc}")
            raise

    return wrapper


def log_call(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator that logs function entry and successful exit."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        logger.debug(f"Entering {func.__qualname__}")
        res = func(*args, **kwargs)
        logger.debug(f"Exiting {func.__qualname__}")
        return res

    return wrapper
