FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib OMP_NUM_THREADS=2 APP_ENV=hosted
COPY requirements*.txt ./
RUN pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-lock.txt -r requirements-phase1.txt -r requirements-phase8_1.txt
COPY . .
RUN useradd --create-home researcher && mkdir -p /app/storage/results && chown researcher /app/storage/results
USER researcher
CMD ["python", "serve.py"]
