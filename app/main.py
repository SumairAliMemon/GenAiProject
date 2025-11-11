"""FastAPI application entrypoint for the GenAi project."""
from fastapi import FastAPI

# Import routes
from app.routes.chat import router as chat_router

# Create FastAPI app
app = FastAPI(
    title="GenAi Project",
    description="Customer support chatbot powered by RAG",
    version="0.1.0",
)

# Include routers
app.include_router(chat_router, prefix="/chat", tags=["chat"])


@app.get("/health", tags=["health"])
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/", tags=["root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Welcome to GenAi Project",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
