FROM python:3.13-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY results ./app/results
RUN useradd --no-create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s CMD ["python", "-c", "import json, urllib.request as u; assert json.load(u.urlopen('http://localhost:8000/api/health'))['ok']"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
