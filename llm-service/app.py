import logging
import time
import os
import psutil
import json
from fastapi import FastAPI, Request
from pydantic import BaseModel
from llama_cpp import Llama
from contextlib import asynccontextmanager
from fastapi.responses import StreamingResponse
from typing import Iterator, Union, Any, Optional
from dotenv import load_dotenv

# Load Environment Variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("LLM-Service")

# Configuration from .env
MODEL_PATH = os.getenv("MODEL_PATH", "../models/gemma-2-2b-it-Q6_K.gguf")
N_CTX = int(os.getenv("CONTEXT_WINDOW", "2048"))
N_THREADS = int(os.getenv("THREADS", str(psutil.cpu_count(logical=False))))
JSON_KEY = os.getenv("JSON_KEY", "score")

logger.info(f"Configuration Loaded:")
logger.info(f"- Model: {MODEL_PATH}")
logger.info(f"- Threads: {N_THREADS}")
logger.info(f"- Context: {N_CTX}")

llm = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm
    logger.info(f"Loading model from {MODEL_PATH}...")
    start_time = time.time()
    try:
        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_batch=512,
            verbose=False
        )
        load_duration = time.time() - start_time
        logger.info(f"Model loaded successfully in {load_duration:.2f} seconds.")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise e
    yield
    logger.info("Shutting down...")

app = FastAPI(lifespan=lifespan)

class PromptRequest(BaseModel):
    prompt: Union[str, dict, Any]
    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.0
    max_tokens: int = 512
    stream: bool = False
    json_mode: bool = True  # Toggle for structured JSON results

def format_data_to_string(data: Any) -> str:
    """Converts JSON profile data into a clean string for the LLM"""
    if isinstance(data, str):
        return data
    if isinstance(data, dict):
        lines = []
        for key, value in data.items():
            if value is None or value == "":
                continue
            if isinstance(value, list):
                value = ", ".join(map(str, value))
            lines.append(f"- {key}: {value}")
        return "\n".join(lines)
    return str(data)

def format_prompt(model_path: str, system_prompt: str, user_prompt_raw: Any, json_mode: bool = True) -> tuple[str, str, str]:
    """
    Detects model type and applies the correct template.
    Returns (formatted_prompt, stop_token, json_start_prefix)
    """
    user_prompt = format_data_to_string(user_prompt_raw)
    name = model_path.lower()
    json_start = f"{{\"{JSON_KEY}\": " if json_mode else ""
    
    # GEMMA Format
    if "gemma" in name:
        prompt = (
            f"<start_of_turn>user\n"
            f"{system_prompt}\n\n"
            f"INPUT:\n{user_prompt}<end_of_turn>\n"
            f"<start_of_turn>model\n"
            f"{json_start}"
        )
        return prompt, "<end_of_turn>", json_start
    
    # PHI Format
    elif "phi" in name:
        prompt = (
            f"Instruct: {system_prompt}\n"
            f"Input: {user_prompt}\n"
            f"Output:\n"
            f"{json_start}"
        )
        return prompt, "\n\n", json_start
    
    # LLAMA / Default Format
    else:
        prompt = (
            f"### System:\n{system_prompt}\n\n"
            f"### User:\n{user_prompt}\n\n"
            f"### Assistant:\n"
            f"{json_start}"
        )
        return prompt, "###", json_start

async def generate_token_stream(req: PromptRequest) -> Iterator[str]:
    formatted_prompt, stop_token, json_start = format_prompt(MODEL_PATH, req.system_prompt, req.prompt, req.json_mode)
    logger.info(f"--- START STREAMING ({os.path.basename(MODEL_PATH)}) ---")
    
    # Pre-yield the part we injected into the prompt
    if json_start:
        yield json_start
    
    try:
        stream = llm(
            formatted_prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            repeat_penalty=1.2,
            stop=["}", stop_token] if req.json_mode else [stop_token],
            stream=True
        )
        for chunk in stream:
            if "choices" in chunk and len(chunk["choices"]) > 0:
                choice = chunk["choices"][0]
                token = choice.get("text", "") or choice.get("delta", {}).get("content", "")
                if token:
                    print(token, end="", flush=True) 
                    yield token
        if req.json_mode:
            yield "}"
        print("\n")
        logger.info(f"--- COMPLETE ---")
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        yield f"\n[Error: {str(e)}]"

@app.post("/generate")
async def generate(req: PromptRequest):
    if llm is None:
        return {"error": "Model not loaded"}, 500
    
    if req.stream:
        return StreamingResponse(
            generate_token_stream(req),
            media_type="application/json"
        )
    else:
        logger.info(f"--- START GENERATION ({os.path.basename(MODEL_PATH)}, JSON={req.json_mode}) ---")
        start_time = time.time()
        formatted_prompt, stop_token, json_start = format_prompt(MODEL_PATH, req.system_prompt, req.prompt, req.json_mode)
        
        try:
            output = llm(
                formatted_prompt,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                repeat_penalty=1.2,
                stop=["}", stop_token] if req.json_mode else [stop_token]
            )
            raw_response = output["choices"][0]["text"].strip()
            
            # Final response construction
            if req.json_mode:
                full_response = json_start + raw_response
                if not full_response.strip().endswith('}'):
                    full_response += "}"
            else:
                full_response = raw_response
            
            duration = time.time() - start_time
            logger.info(f"Finished in {duration:.2f}s")
            
            return {
                "response": full_response,
                "stats": {
                    "duration": duration,
                    "tokens": output["usage"]["total_tokens"]
                }
            }
        except Exception as e:
            logger.error(f"Error: {str(e)}")
            return {"error": str(e)}, 500

@app.get("/config")
async def get_config():
    """Returns the current model configuration"""
    return {
        "model": os.path.basename(MODEL_PATH),
        "threads": N_THREADS,
        "context_window": N_CTX,
        "json_key": JSON_KEY
    }
