FROM python:3.13.18-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first, so a code change does not download them again.
COPY pyproject.toml ./
RUN python -c "import tomllib; print(*tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies'], sep='\n')" > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt

# The volume path must not exist in the FFmpeg image. Docker would copy that folder's root
# ownership into the empty volume, and the unprivileged user could not write to it.
COPY README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 10001 evlab \
    && mkdir -p /app/runs /clips \
    && chown evlab:evlab /app/runs /clips

USER evlab
ENTRYPOINT ["python", "-m", "evlab"]
CMD ["run", "--scenario", "two-camera-handoff", "--seed", "7", "--out", "runs/demo"]
