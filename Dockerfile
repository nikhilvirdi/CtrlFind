FROM python:3.11-slim

WORKDIR /app

# Use the CPU build of PyTorch for the demo.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt

COPY demo.py .
COPY src/__init__.py src/cache.py src/config.py src/data.py src/encoder.py src/evolution.py src/execute.py src/ranking.py src/versions.py src/

ENV HOST=0.0.0.0
EXPOSE 7860
CMD ["python", "demo.py"]
