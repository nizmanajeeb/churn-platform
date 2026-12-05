"""Global exception handlers mapping domain exceptions to structured JSON responses."""

import logging
from typing import Any, Dict
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from churn.exceptions import (
    ChurnException,
    DataValidationError,
    ModelNotFoundError,
    PredictionInputError,
)
from churn.services.what_if import WhatIfValidationError

logger = logging.getLogger("churn.api.errors")


def register_exception_handlers(app: FastAPI) -> None:
    """Registers centralized exception handlers on the FastAPI application."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Transforms Pydantic validation errors into clean, per-field error messages."""
        formatted_errors = []
        for error in exc.errors():
            loc = " -> ".join(str(item) for item in error.get("loc", []) if item != "body")
            formatted_errors.append(
                {
                    "field": loc or "input",
                    "message": error.get("msg", "Invalid value"),
                    "type": error.get("type", "value_error"),
                }
            )

        logger.warning(f"Request validation failure on {request.url.path}: {formatted_errors}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "Unprocessable Entity",
                "message": "Input validation failed on one or more fields.",
                "errors": formatted_errors,
            },
        )

    @app.exception_handler(DataValidationError)
    async def data_validation_handler(request: Request, exc: DataValidationError) -> JSONResponse:
        """Handles domain DataValidationError with full error listing."""
        logger.warning(f"Domain data validation failed on {request.url.path}: {exc.errors}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "DataValidationError",
                "message": exc.message,
                "errors": exc.errors,
            },
        )

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(request: Request, exc: ModelNotFoundError) -> JSONResponse:
        """Returns 503 Service Unavailable when model artifacts have not yet been trained."""
        logger.error(f"Model not found: {exc.message}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": "ModelNotFoundError",
                "message": exc.message,
                "hint": "Please execute `python -m churn.cli train` before requesting predictions.",
            },
        )

    @app.exception_handler(PredictionInputError)
    async def prediction_input_handler(request: Request, exc: PredictionInputError) -> JSONResponse:
        """Handles prediction input errors."""
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "PredictionInputError",
                "message": exc.message,
            },
        )

    @app.exception_handler(WhatIfValidationError)
    async def what_if_validation_handler(request: Request, exc: WhatIfValidationError) -> JSONResponse:
        """Handles What-If domain and cross-field consistency errors as HTTP 422."""
        logger.warning(f"What-If validation failed on {request.url.path}: {exc.errors}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "Unprocessable Entity",
                "message": str(exc),
                "errors": exc.errors,
            },
        )

    @app.exception_handler(ChurnException)
    async def generic_churn_exception_handler(request: Request, exc: ChurnException) -> JSONResponse:
        """Fallback handler for generic domain exceptions."""
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": exc.__class__.__name__,
                "message": exc.message,
            },
        )
