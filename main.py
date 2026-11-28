import os
import yaml
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from llama_cpp import Llama

# Загружаем конфиг
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

app = FastAPI(title="DarkNode AI", description="Local Uncensored AI Agent")
templates = Jinja2Templates(directory="templates")

# Инициализация модели (при старте)
print(f"Loading model from {config['model']['path']}...")
llm = Llama(
    model_path=config['model']['path'],
    n_ctx=config['model']['n_ctx'],
    n_threads=config['model']['n_threads'],
    n_gpu_layers=config['model']['n_gpu_layers'],
    verbose=False
)
print("Model loaded successfully.")

class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = 0.8
    max_tokens: int = 512

@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/generate")
async def generate_text(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    
    try:
        # Генерация текста
        output = llm(
            req.prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            echo=False
        )
        generated_text = output['choices'][0]['text']
        return {"status": "success", "response": generated_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config['server']['host'], port=config['server']['port'])