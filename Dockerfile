FROM python:3.11-slim

# Keep Python output unbuffered and pip lean
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    python -m pip install --upgrade pip && \
    pip install -r requirements.txt

# Bring in the rest of the codebase
COPY . .

# Expose Streamlit port
EXPOSE 6060

# Launch Streamlit app
CMD ["streamlit", "run", "main.py", "--server.port=6060", "--server.address=0.0.0.0"]
