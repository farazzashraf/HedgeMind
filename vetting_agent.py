import sys
import os
import json
import time
from groq import Groq
from api.data_pipeline import DatabaseManager

# --- STAGE 1: CONFIGURATION (THE FIX) ---
# Groq Free Tier Limit = 12,000 Tokens (~48k chars).
# We set a safety limit of 35,000 chars (~9k tokens) to leave room for the answer.
MAX_CONTEXT_CHARS = 35000 
SNIPPET_SIZE = 1000  # Smaller snippets to fit more files
# ----------------------------------------

# 1. SETUP
if len(sys.argv) < 2:
    print("Error: No URL provided")
    sys.exit(1)

repo_url = sys.argv[1]
google_key = os.environ.get("GOOGLE_API_KEY")
groq_key = os.environ.get("GROQ_API_KEY")

if not google_key or not groq_key:
    print("❌ Error: Missing API Keys. Need GOOGLE_API_KEY and GROQ_API_KEY.")
    sys.exit(1)

print(f"🚀 Vetted Agent Starting for: {repo_url}")

# 2. INGESTION (Google Embeddings)
try:
    db_manager = DatabaseManager()
    print("... Cloning and Parsing Repository ...")
    documents = db_manager.prepare_database(
        repo_url_or_path=repo_url,
        repo_type="github",
        embedder_type="google" 
    )
    print(f"✅ Ingestion Complete. Found {len(documents)} valid files.")
except Exception as e:
    print(f"❌ Critical Engine Failure: {e}")
    sys.exit(1)

# 3. CONTEXT OPTIMIZATION (The Diet)
print("... Compressing Codebase to fit Free Tier ...")

file_tree = [doc.meta_data.get('file_path', 'unknown') for doc in documents]
key_code_snippets = []
current_chars = 0

# Strict Priority: Only look at the "Brain" of the app
priority_patterns = [
    'package.json', 'requirements.txt', 'Dockerfile',  # Config
    'src/index', 'src/main', 'app.py', 'main.py',      # Entry
    'auth', 'security',                                # Critical
    'api', 'routes', 'models'                          # Logic
]

def get_priority_score(doc):
    path = doc.meta_data.get('file_path', '').lower()
    for i, pattern in enumerate(priority_patterns):
        if pattern in path: return i
    if path.count('/') == 0: return 99 
    return 100 

documents.sort(key=get_priority_score)

for doc in documents:
    # HARD STOP to prevent 413 Errors
    if current_chars > MAX_CONTEXT_CHARS:
        break

    path = doc.meta_data.get('file_path', '')
    is_priority = any(p in path.lower() for p in priority_patterns)
    is_root = path.count('/') == 0
    
    # Only include priority files to save space
    if is_priority or is_root:
        content = doc.text[:SNIPPET_SIZE]
        snippet = f"--- FILE: {path} ---\n{content}\n...\n"
        key_code_snippets.append(snippet)
        current_chars += len(snippet)

full_context = "\n".join(key_code_snippets)
print(f"📦 Payload Size: {len(full_context)} chars (approx {len(full_context)//4} tokens)")

# 4. THE GRADING
# We use the model you requested: gpt-oss-120b
target_model = "llama-3.3-70b-versatile"
print(f"... Grading Codebase with {target_model} ...")

client = Groq(api_key=groq_key)

prompt = f"""
You are the Vetted.ai CTO. 

PROJECT FILES:
{json.dumps(file_tree[:40], indent=2)}

CODE SNIPPETS:
{full_context}

TASK:
Grade this project (0-100) on Security, Architecture, Modernity.
Return ONLY valid JSON.

{{
  "score": 85,
  "summary": "...",
  "security_issues": ["..."],
  "tech_stack": ["..."]
}}
"""

try:
    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": prompt}
        ],
        model=target_model,
        response_format={"type": "json_object"}
    )
    
    result = response.choices[0].message.content
    print("FINAL_REPORT_START")
    print(result)
    print("FINAL_REPORT_END")

except Exception as e:
    print(f"❌ Grading Failed: {e}")