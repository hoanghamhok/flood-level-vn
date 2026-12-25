FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY floodlevel ./floodlevel
COPY web ./web
COPY models/deploy.json models/flood_fp32.onnx models/yolox_s.onnx ./models/
RUN useradd --create-home app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "floodlevel.server:app", "--host", "0.0.0.0", "--port", "8000"]
