# CPU image. For GPU use the published image: docker pull weiandu/cclmoff:gpu
FROM python:3.10-slim

WORKDIR /workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# RNA-FM weights are downloaded on first use unless RNA_FM_CHECKPOINT is set.
ENV RNA_FM_CHECKPOINT=""

CMD ["python", "-c", "import my_model; print('CCLMoff image ready')"]
