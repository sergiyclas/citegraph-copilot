FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# One image for every service; docker-compose picks the entrypoint per container.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8070"]
