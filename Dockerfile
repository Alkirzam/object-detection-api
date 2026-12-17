FROM python:3.11-slim
LABEL description="VisionCore YOLOv8 Wildlife Detection"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 fonts-dejavu-core libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p static/uploads/originals static/uploads/classified
ENV FLASK_ENV=production
EXPOSE 5000
CMD ["gunicorn","--bind","0.0.0.0:5000","--workers","2","--timeout","120","app:app"]
