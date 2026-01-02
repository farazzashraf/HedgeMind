# Use Python 3.11-slim (Best balance of size and compatibility)
FROM python:3.11-slim

# 1. Install System Dependencies
# Git is required for the 'download_repo' function in data_pipeline.py
RUN apt-get update && apt-get install -y git curl && rm -rf /var/lib/apt/lists/*

# 2. Set Work Directory
WORKDIR /app

# 3. Install Python Dependencies
# We install the exact libraries your engine needs
RUN pip install adalflow tiktoken gitpython fastapi uvicorn openai requests types-requests aiohttp google-generativeai faiss-cpu langid jinja2 python-dotenv ollama boto3 websockets azure-identity azure-core mlflow groq
# 4. Copy the Engine (The 'api' folder you extracted)
COPY api/ ./api/    

# 5. Copy Your wrapper script
COPY vetting_agent.py .

# 6. Default Command
ENTRYPOINT ["python", "vetting_agent.py"]