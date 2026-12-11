ARG PYTHON_IMAGE
ARG NODE_IMAGE
ARG NGINX_IMAGE

FROM ${NODE_IMAGE} AS build-frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN node --version && npm --version && npm ci
COPY frontend/index.html frontend/tsconfig*.json frontend/vite.config.ts ./
COPY frontend/src ./src
COPY frontend/public ./public
RUN npm run build

FROM ${PYTHON_IMAGE} AS backend
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libc-bin=2.36-9+deb12u15 libc6=2.36-9+deb12u15 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY backend/requirements-prod.txt /app/requirements-prod.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install --timeout 120 --retries 4 --only-binary=:all: -r requirements-prod.txt && python -m pip check && install -d -m 0750 -o 10001 -g 10001 /var/lib/tesis
COPY backend/app ./backend/app
COPY config/series_seleccionadas.json ./config/series_seleccionadas.json
COPY scripts/analizar_periodo_seleccion.py scripts/linea_base_prediccion.py scripts/modelos_prediccion.py scripts/perfil_global_csv.py scripts/preparar_series_modelado.py scripts/variables_predictoras.py ./scripts/
COPY deploy/storage.py ./deploy/storage.py
USER 10001:10001
RUN python --version && python -c 'import platform, sqlite3; from backend.app.main import app; from scripts import modelos_prediccion; assert platform.machine() == "x86_64"; assert sqlite3.connect(":memory:").execute("SELECT json_valid(?)", ("{}",)).fetchone()[0] == 1; print("SQLite", sqlite3.sqlite_version, "routes", len(app.routes))'
CMD ["python", "-m", "deploy.storage", "serve"]

FROM ${NGINX_IMAGE} AS proxy
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libc-bin=2.41-12+deb13u6 libc6=2.41-12+deb13u6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build-frontend /build/dist/ /usr/share/nginx/html/
COPY deploy/nginx.conf.template /etc/nginx/templates/default.conf.template
