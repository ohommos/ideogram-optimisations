FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "torch>=2.11" torchvision runpod \
 && pip install --no-cache-dir "git+https://github.com/ideogram-oss/ideogram4.6@8d4685de27e2ba222dee8c757842c923f4cbb67d"
WORKDIR /app
COPY engine.py runpod_handler.py /app/
CMD ["python", "-u", "/app/runpod_handler.py"]
