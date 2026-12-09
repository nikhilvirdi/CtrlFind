# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS resolver

FROM python:3.11.18-slim-trixie@sha256:807598ca5fc229ee3c3df79960185d05138befcd43ebc337d0a0ac3d19612285 AS runtime
RUN --mount=type=bind,source=debian-security.lock,target=/tmp/security.lock,ro \
    --mount=type=tmpfs,target=/var/lib/apt/lists \
    --mount=type=tmpfs,target=/var/tmp/updates \
    set -eu; apt-get update -qq -o Acquire::Retries=2; cd /var/tmp/updates; \
    while read -r package version digest; do \
        install -d -o _apt -g root "$package"; \
        (cd "$package"; apt-get download "$package=$version"; set -- *.deb; \
         test "$#" -eq 1; printf '%s  %s\n' "$digest" "$1" | sha256sum -c -); \
    done < /tmp/security.lock; \
    DEBIAN_FRONTEND=noninteractive dpkg --install ./*/*.deb
RUN --mount=from=resolver,source=/uv,target=/usr/local/bin/uv,ro \
    uv --no-config pip uninstall --system pip setuptools wheel
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 HOME=/tmp
WORKDIR /tmp
USER 65534:65534

# Use the reviewed CPython rebuild for the default candidate interpreter.
FROM runtime AS worker-python
USER root
ADD --checksum=sha256:5d3be3d499b5b68b95f06e310a1d79fddaad5012b0b657f292e649bda355b749 \
    https://github.com/astral-sh/python-build-standalone/releases/download/20261201/cpython-3.11.18%2B20261201-x86_64-unknown-linux-gnu-install_only.tar.gz \
    /tmp/worker-python.tar.gz
RUN mkdir -p /opt/worker-python \
    && tar -xzf /tmp/worker-python.tar.gz -C /opt/worker-python --strip-components=1 \
    && /opt/worker-python/bin/python -c 'import ssl, pyexpat, sqlite3; assert ssl.OPENSSL_VERSION.split()[1] == "3.5.10"; assert pyexpat.EXPAT_VERSION == "expat_2.11.0"; assert sqlite3.sqlite_version == "3.54.1"'
RUN --mount=from=resolver,source=/uv,target=/usr/local/bin/uv,ro \
    uv --no-config pip uninstall --python /opt/worker-python/bin/python pip setuptools wheel

FROM runtime AS worker
COPY --from=worker-python /opt/worker-python /opt/worker-python
ENV PATH=/opt/worker-python/bin:$PATH
CMD ["python", "-c", "raise SystemExit('Start this image from the offline verification controller')"]

FROM runtime AS demo-build
USER root
COPY pyproject.toml uv.lock /build/
WORKDIR /build
ENV UV_PROJECT_ENVIRONMENT=/opt/ctrlfind UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
RUN --mount=from=resolver,source=/uv,target=/usr/local/bin/uv,ro \
    uv --no-config sync --locked --no-dev --extra demo --no-build --no-cache

FROM runtime AS demo
WORKDIR /app
COPY --from=demo-build /opt/ctrlfind /opt/ctrlfind
COPY demo.py .
COPY src/ src/
ENV PATH=/opt/ctrlfind/bin:$PATH CTRLFIND_CONTAINER_DEMO=1 \
    HF_HOME=/tmp/huggingface GRADIO_ANALYTICS_ENABLED=false
EXPOSE 7860
CMD ["python", "demo.py"]
