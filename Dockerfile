FROM node:22-trixie-slim

ENV NODE_ENV=production \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ML_PYTHON_BIN=/opt/bestfit_ml_venv/bin/python

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      python3 \
      python3-pip \
      python3-venv \
      libgl1 \
      libglib2.0-0 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json ./
RUN npm ci

COPY . .

RUN python3 -m venv /opt/bestfit_ml_venv \
    && /opt/bestfit_ml_venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/bestfit_ml_venv/bin/pip install --no-cache-dir -r bestfit-ml/requirements.txt \
    && npm run build

EXPOSE 3000
USER node

CMD ["npm", "start"]
