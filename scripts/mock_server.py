"""Tiny OpenAI-compatible streaming server for trying the dashboard without a GPU."""
import asyncio, json, os, sys
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import uvicorn

app = FastAPI()

DELAY = float(os.getenv("MOCK_DELAY", "0.01"))  # seconds per token; raise it to fake a slower engine

@app.get("/v1/models")
async def models():
    return {"data": [{"id": "qwen2.5:1.5b"}, {"id": "Qwen/Qwen2.5-1.5B-Instruct"}, {"id": "llama3.2:3b"}]}

@app.post("/v1/chat/completions")
async def chat(body: dict):
    n = int(body.get("max_tokens", 32))
    async def gen():
        await asyncio.sleep(0.05)
        for i in range(n):
            yield "data: " + json.dumps({"choices": [{"delta": {"content": f"tok{i} "}}]}) + "\n\n"
            await asyncio.sleep(DELAY)
        yield "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": n}}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("MOCK_PORT", "9000")))
